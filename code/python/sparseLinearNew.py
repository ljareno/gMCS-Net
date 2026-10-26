# =========================
# Sparse linear layer
# =========================

"""
Sparse linear layer with user-defined connectivity, used by gMCS-Net (neural_network.py)
to build the gene and gMCS layers.

The layer stores only the non-zero entries of the weight matrix (an index buffer of shape
(2, nnz) and a vector of nnz learnable weights) and computes y = x A^T + b with
torch.sparse.mm, so its memory cost scales with the number of connections instead of
in_features * out_features. It is based on https://github.com/hyeon95y/SparseLinear, with
modifications to reduce the memory required.

The connectivity can be given explicitly (as in gMCS-Net, where it encodes gene -> gMCS
membership), sampled at random for a target sparsity, or generated with a small-world
pattern. Optionally, the structure can be updated dynamically during training by pruning
and regrowing connections.
"""

import math
import warnings

import numpy as np
import torch
import torch.nn as nn
try:
    import torch_sparse
    _HAS_TORCH_SPARSE = True
except ImportError:
    torch_sparse = None
    _HAS_TORCH_SPARSE = False


# ---- optional torch_sparse dependency ----
# torch_sparse is only needed for coalescing the connectivity indices in SparseLinearNew.__init__;
# the forward pass uses native torch.sparse operations. Because torch_sparse is a compiled
# extension tied to a specific torch/CUDA build, it is optional: when it is not installed,
# _coalesce below reproduces torch_sparse.coalesce with plain PyTorch.
def _coalesce(indices, values, out_features, in_features):
    """
    Sort sparse indices row-major and sum the values of duplicated (row, col) pairs.

    Equivalent to ``torch_sparse.coalesce(indices, values, out_features, in_features)``,
    which is called directly when torch_sparse is installed.

    Parameters
    ----------
        indices: torch.LongTensor
            Tensor of shape (2, nnz); row 0 holds output indices, row 1 holds input indices.
        values: torch.Tensor
            Tensor of shape (nnz,) with the value of each entry.
        out_features: int
            Number of rows of the sparse matrix.
        in_features: int
            Number of columns of the sparse matrix.

    Returns
    -------
        indices: torch.LongTensor
            Sorted, unique indices of shape (2, nnz').
        values: torch.Tensor
            Values aligned with the returned indices (duplicates summed).
    """
    if _HAS_TORCH_SPARSE:
        return torch_sparse.coalesce(indices, values, out_features, in_features)

    # Encode each (row, col) pair as a single integer key and sort by it (row-major order)
    key = indices[0].to(torch.int64) * in_features + indices[1].to(torch.int64)
    key, order = torch.sort(key)
    values = values[order]

    keep = torch.ones_like(key, dtype=torch.bool)
    keep[1:] = key[1:] != key[:-1]
    if not bool(keep.all()): # duplicated entries: add them up
        segment = torch.cumsum(keep.to(torch.int64), 0) - 1
        summed = torch.zeros(int(segment[-1]) + 1, dtype=values.dtype, device=values.device)
        summed.index_add_(0, segment, values)
        values = summed
        key = key[keep]

    # Decode the keys back into (row, col) pairs
    return torch.stack((torch.div(key, in_features, rounding_mode="floor"),
                        key % in_features)), values


class SparseLinearNew(nn.Module):
    """
    Sparse linear layer that applies :math:`y = xA^T + b` with a sparse weight matrix A.

    Args:
        in_features: size of each input sample
        out_features: size of each output sample
        bias: If set to ``False``, the layer will not learn an additive bias.
            Default: ``True``
        sparsity: sparsity of weight matrix
            Default: 0.9
        connectivity: user defined sparsity matrix
            Default: None
        small_world: boolean flag to generate small world sparsity
            Default: ``False``
        dynamic: boolean flag to dynamically change the network structure
            Default: ``False``
        deltaT (int): frequency for growing and pruning update step
            Default: 6000
        Tend (int): stopping time for growing and pruning algorithm update step
            Default: 150000
        alpha (float): f-decay parameter for cosine updates
            Default: 0.1
        max_size (int): maximum number of entries allowed before chunking occurs
            Default: 1e8

    Shape:
        - Input: :math:`(N, *, H_{in})` where :math:`*` means any number of
          additional dimensions and :math:`H_{in} = \text{in\_features}`
        - Output: :math:`(N, *, H_{out})` where all but the last dimension
          are the same shape as the input and :math:`H_{out} = \text{out\_features}`.

    Attributes:
        weight: the learnable weights of the module of shape
            :math:`(\text{out\_features}, \text{in\_features})`. The values are
            initialized from :math:`\mathcal{U}(-\sqrt{k}, \sqrt{k})`, where
            :math:`k = \frac{1}{\text{in\_features}}`
        bias: the learnable bias of the module of shape :math:`(\text{out\_features})`.
            If :attr:`bias` is ``True``, the values are initialized from
            :math:`\mathcal{U}(-\sqrt{k}, \sqrt{k})` where
            :math:`k = \frac{1}{\text{in\_features}}`

    Examples::
        >>> m = SparseLinearNew(20, 30)
        >>> input = torch.randn(128, 20)
        >>> output = m(input)
        >>> print(output.size())
        torch.Size([128, 30])
    """

    def __init__(self, in_features, out_features, bias=True, sparsity=0.9, connectivity=None, small_world=False, dynamic=False, deltaT=6000, Tend=150000, alpha=0.1, max_size=1e8):
        assert in_features < 2**31 and out_features < 2**31 and sparsity < 1.0
        assert connectivity is None or not small_world, "Cannot specify connectivity along with small world sparsity"
        if connectivity is not None:
            assert isinstance(connectivity, torch.LongTensor) or isinstance(connectivity, torch.cuda.LongTensor), "Connectivity must be a Long Tensor"
            assert connectivity.shape[0]==2 and connectivity.shape[1]>0, "Input shape for connectivity should be (2,nnz)"
            assert connectivity.shape[1] <= in_features*out_features, "Nnz can't be bigger than the weight matrix"
        super(SparseLinearNew, self).__init__()
        self.in_features = in_features
        self.out_features = out_features
        self.connectivity = connectivity
        self.small_world = small_world
        self.dynamic = dynamic
        self.max_size = max_size

        # Generate and coalesce indices
        coalesce_device = torch.device('cuda') if torch.cuda.is_available() else torch.device('cpu') # Faster to coalesce on GPU
        if not small_world:
            if connectivity is None:
                self.sparsity = sparsity
                nnz = round((1.0-sparsity) * in_features * out_features)
                if in_features * out_features <= 10**8:
                    indices = np.random.choice(in_features * out_features, nnz, replace=False)
                    indices = torch.as_tensor(indices, device=coalesce_device)
                    row_ind = indices.floor_divide(in_features)
                    col_ind = indices.fmod(in_features)
                else:
                    warnings.warn("Matrix too large to sample non-zero indices without replacement, sparsity will be approximate", RuntimeWarning)
                    row_ind = torch.randint(0, out_features, (nnz,), device=coalesce_device)
                    col_ind = torch.randint(0, in_features, (nnz,), device=coalesce_device)
                indices = torch.stack((row_ind, col_ind))
            else:
                # User defined sparsity
                nnz = connectivity.shape[1]
                self.sparsity = nnz/(out_features*in_features)
                connectivity = connectivity.to(device=coalesce_device)
                indices = connectivity

        else:
            # Generate small-world sparsity
            self.sparsity = sparsity
            nnz = round((1.0-sparsity) * in_features * out_features)
            assert nnz > min(in_features, out_features), 'The matrix is too sparse for small-world algorithm; please decrease sparsity'
            offset = abs(out_features - in_features) / 2.

            # Node labels
            inputs = torch.arange(1 + offset * (out_features > in_features), in_features + 1 + offset * (out_features > in_features), device=coalesce_device)
            outputs = torch.arange(1 + offset * (out_features < in_features), out_features + 1 + offset * (out_features < in_features), device=coalesce_device)

            total_data = in_features * out_features # Total params
            chunks = math.ceil(total_data / self.max_size)
            split_div = max(in_features, out_features) // chunks # Full chunks
            split_mod = max(in_features, out_features) % chunks # Remaining chunk
            idx = torch.repeat_interleave(torch.Tensor([split_div]), chunks).int().to(device=coalesce_device)
            idx[:split_mod] += 1
            idx = torch.cumsum(idx, dim=0)
            idx = torch.cat([torch.LongTensor([0]).to(device=coalesce_device), idx])

            count = 0

            rows = torch.empty(0).long().to(device=coalesce_device)
            cols = torch.empty(0).long().to(device=coalesce_device)

            def small_world_chunker(inputs, outputs, nnz):
                pair_distance = inputs.view(-1, 1) - outputs
                arg = torch.abs(pair_distance) + 1.
                # Bisection search for the exponent lambda so that the expected number of
                # connections, sum((|i - j| + 1)^(-lambda)), matches nnz
                error = float('inf')
                L, U = 1e-5, 5.
                lamb = 1. # initial guess
                itr = 1
                error_threshold = 10.
                max_itr = 1000
                P = arg**(-lamb)
                P_sum = P.sum()
                error = abs(P_sum - nnz)

                while error > error_threshold:
                    assert itr <= max_itr, 'No solution found; please try different network sizes and sparsity levels'
                    if P_sum < nnz:
                        U = lamb
                        lamb = (lamb + L) / 2.
                    elif P_sum > nnz:
                        L = lamb
                        lamb = (lamb + U) / 2.

                    P = arg**(-lamb)
                    P_sum = P.sum()
                    error = abs(P_sum - nnz)
                    itr += 1
                return P

            # Sample connections chunk by chunk to bound memory use
            for i in range(chunks):
                inputs_ = inputs[idx[i]:idx[i+1]] if out_features <= in_features else inputs
                outputs_ = outputs[idx[i]:idx[i+1]] if out_features > in_features else outputs

                y = small_world_chunker(inputs_, outputs_, round(nnz / chunks))
                ref = torch.rand_like(y)

                mask = torch.empty(y.shape, dtype=bool).to(device=coalesce_device)
                mask[y < ref] = False
                mask[y >= ref] = True

                rows_, cols_ = mask.to_sparse().indices()

                rows = torch.cat([rows, rows_ + idx[i]])
                cols = torch.cat([cols, cols_])

            indices = torch.stack((cols, rows))
            nnz = indices.shape[1]

        values = torch.empty(nnz, device=coalesce_device)

        # Sort indices row-major and merge duplicates
        indices, values = _coalesce(indices, values, out_features, in_features)

        self.register_buffer('indices', indices.cpu())
        self.weights = nn.Parameter(values.cpu())

        if bias:
            self.bias = nn.Parameter(torch.Tensor(out_features))
        else:
            self.register_parameter('bias', None)

        if self.dynamic:
            self.deltaT = deltaT
            self.Tend = Tend
            self.alpha = alpha
            self.itr_count = 0

        self.reset_parameters()

    def reset_parameters(self):
        """
        Initialise weights and bias from U(-1/sqrt(in_features), 1/sqrt(in_features)).
        """
        bound = 1 / self.in_features**0.5
        nn.init.uniform_(self.weights, -bound, bound)
        if self.bias is not None:
            nn.init.uniform_(self.bias, -bound, bound)

    @property
    def weight(self):
        """
        Return a torch.sparse.FloatTensor view of the underlying weight matrix.

        This is only for inspection purposes and should not be modified or used in any
        autograd operations.

        Returns
        -------
            weight: torch.sparse.FloatTensor
                Detached, coalesced sparse matrix of shape (out_features, in_features).
        """
        weight = torch.sparse.FloatTensor(self.indices, self.weights, (self.out_features, self.in_features))
        return weight.coalesce().detach()

    def forward(self, inputs):
        """
        Apply the sparse linear transformation.

        Parameters
        ----------
            inputs: torch.Tensor
                Tensor of shape (N, *, in_features).

        Returns
        -------
            output: torch.Tensor
                Tensor of shape (N, *, out_features).
        """
        if self.dynamic:
            self.itr_count+= 1
        output_shape = list(inputs.shape)
        output_shape[-1] = self.out_features

        # Handle dynamic sparsity
        if self.training and self.dynamic and self.itr_count < self.Tend and self.itr_count%self.deltaT==0:

            # Drop criterion: prune the k weights with the smallest magnitude (cosine-decayed fraction)
            f_decay = self.alpha * (1 + math.cos(self.itr_count * math.pi/self.Tend))/2
            k = int(f_decay *( 1 - self.sparsity ) * self.weights.view(-1,1).shape[0])
            n = self.weights.shape[0]

            _, lm_indices = torch.topk(-torch.abs(self.weights),n-k, largest=False, sorted=False)

            self.indices = torch.index_select(self.indices,1, lm_indices)
            self.weights = nn.Parameter(torch.index_select(self.weights, 0, lm_indices))

            device = inputs.device
            # Growth criterion: append k new zero-valued connections and grow them with GrowConnections
            # (GrowConnections is not defined in this module; dynamic=True is not used by gMCS-Net)
            self.weights = nn.Parameter(torch.cat((self.weights,((torch.zeros(k))).to(device=device)),dim=0))
            self.indices = torch.cat((self.indices,torch.zeros((2,k), dtype=torch.long).to(device=device)),dim=1)
            output = GrowConnections.apply( inputs, self.weights, k, self.indices, (self.out_features, self.in_features), self.max_size)

        else:

            if len(output_shape) == 1: inputs = inputs.view(1, -1)
            inputs = inputs.flatten(end_dim=-2)

            # ---- sparse matrix product: y = x A^T + b ----
            sparseMatrix = torch.sparse.FloatTensor(
                self.indices,
                self.weights,
                torch.Size([self.out_features, self.in_features]),)

            output = torch.sparse.mm(sparseMatrix, inputs.t()).t()

            if self.bias is not None:
                output += self.bias

        return output.view(output_shape)


    def extra_repr(self):
        """
        Return the string shown when the module is printed.
        """
        return 'in_features={}, out_features={}, bias={}, sparsity={}, connectivity={}, small_world={}'.format(
            self.in_features, self.out_features, self.bias is not None, self.sparsity, self.connectivity, self.small_world)
