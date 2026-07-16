
########## Libraries ##########

library(openxlsx)
library(stringr)
library(data.table)
library(stringr)

rm(list=ls())
setwd("C:/Users/nbarrenac/OneDrive - Tecnun/Postdoc/Laura/2025-12-09_Weights_and_bias_lists/To_Laura/")


# -------------------------
# DATA LOADING
# -------------------------

w_neg_b_pos <- read.xlsx("Data/thresholds.xlsx", sheet = 1)
w_b_neg <- read.xlsx("Data/thresholds.xlsx", sheet = 2)
genes_index <- fread("Data/genes_index.txt")

RPMI <- fread("growthMediums/RPMI_FBS.txt", header = F, sep = "\n")
DMEM <- fread("growthMediums/DMEM.txt", header = F, sep = "\n")
EMEM <- fread("growthMediums/EMEM.txt", header = F, sep = "\n")
IMDM <- fread("growthMediums/IMDM.txt", header = F, sep = "\n")
McCoy <- fread("growthMediums/McCoys5A.txt", header = F, sep = "\n")
MEM <- fread("growthMediums/MEM.txt", header = F, sep = "\n")

G_matrix <- fread("Data/G_matrix.txt")
G_ind <- fread("Data/G_ind.txt", header = F)

reactions <- fread("Data/reactions.txt", header = F)
humanGEM <- read.xlsx("Data/HumanGEM.xlsx")
rownames(humanGEM) <- humanGEM$ID


# -------------------------
# GENES WITH w < 0 AND b > 0
# -------------------------

df_w_neg_b_pos <- data.frame()
i <- 1
for (i in 1: length(w_neg_b_pos$gene_ENSEMBL)){
  gene <- w_neg_b_pos$gene_ENSEMBL[i]
  
  pos <- which(grepl(gene, G_ind$V1))
  df1 <- as.data.frame(G_ind$V1[pos])
  
  # Find reactions linked to the gene
  pos_reaction <- vector()
  for (j in 1:length(pos)){
    pos_reaction <- c(pos_reaction, which(G_matrix[pos[j],]==1))
  }
  cont <- 0
  gpr <- vector()
  subsystem <- vector()
  reaction <- vector()
  mets <- vector()
  
  # Loop over reactions
  for (j in 1:length(pos_reaction)){
    if (grepl(gene, humanGEM[reactions$V1[pos_reaction[j]], "GENE.ASSOCIATION"])){
      cont <- cont+1
      
      # Store reaction information
      gpr[cont] <- humanGEM[reactions$V1[pos_reaction[j]], "GENE.ASSOCIATION"]
      subsystem[cont] <- humanGEM[reactions$V1[pos_reaction[j]], "SUBSYSTEM"]
      reaction[cont] <- humanGEM[reactions$V1[pos_reaction[j]], "EQUATION"]
      
      # Extract metabolite names from reaction equation
      metabolites <- str_extract_all(
        reaction[cont],
        "(?<=\\s|^)[A-Za-z0-9\\-\\+]+(?: [A-Za-z0-9\\-\\+]+)*(?=\\[)"
      )
      metabolites <- lapply(metabolites, trimws)
      metabolites <- unique(unlist(metabolites))
      metabs <- gsub("^\\+\\s*", "", metabolites)
      metabolites <- unique(metabs)
      
      # Count metabolites present in each medium
      a <- sum(metabolites %in% RPMI$V1)
      b <- sum(metabolites %in% DMEM$V1)
      c <- sum(metabolites %in% EMEM$V1)
      d <- sum(metabolites %in% IMDM$V1)
      e <- sum(metabolites %in% McCoy$V1)
      f <- sum(metabolites %in% MEM$V1)
      
      # Annotate media where metabolites are present
      if ((a+b+c+d+e+f)>0){
        
        if (a > 0){
          mets[cont] <- paste0(mets[cont], "_RPMI:", paste(metabolites[metabolites %in% RPMI$V1], collapse = ";"))
        }
        if (b > 0){
          mets[cont] <- paste0(mets[cont], "_DMEM:", paste(metabolites[metabolites %in% DMEM$V1], collapse = ";"))
        }
        if (c > 0){
          mets[cont] <- paste0(mets[cont], "_EMEM:", paste(metabolites[metabolites %in% EMEM$V1], collapse = ";"))
        }
        if (d > 0){
          mets[cont] <- paste0(mets[cont], "_IMDM:", paste(metabolites[metabolites %in% IMDM$V1], collapse = ";"))
        }
        if (e > 0){
          mets[cont] <- paste0(mets[cont], "_McCoy:", paste(metabolites[metabolites %in% McCoy$V1], collapse = ";"))
        }
        if (f > 0){
          mets[cont] <- paste0(mets[cont], "_MEM:", paste(metabolites[metabolites %in% MEM$V1], collapse = ";"))
        }
        
      }else{
        mets[cont] <- "NA_"
      }
    }
    
  }
  
  mets <- gsub("NA_", "", mets)
  if (length(mets)==0){
    mets <- rep("NA", length(subsystem))
  }
  
  df1_final <- data.frame( gene = rep(gene, length(subsystem)), 
                           gene_symbol = rep(genes_index$V2[genes_index$V1 %in% gene], length(subsystem)),
                           reaction = reaction,
                           subsystem = subsystem,
                           gpr = gpr,
                           mets = mets)
  df_w_neg_b_pos <- rbind(df_w_neg_b_pos, df1_final)
}


# -------------------------
# ALWAYS INACTIVE GENES
# -------------------------

df_w_b_neg <- data.frame()

for (i in 1: length(w_b_neg$gene_ENSEMBL)){
  gene <- w_b_neg$gene_ENSEMBL[i]
  
  pos <- which(grepl(gene, G_ind$V1))
  df1 <- as.data.frame(G_ind$V1[pos])
  
  pos_reaction <- vector()
  for (j in 1:length(pos)){
    pos_reaction <- c(pos_reaction, which(G_matrix[pos[j],]==1))
  }
  
  gpr <- vector()
  subsystem <- vector()
  reaction <- vector()
  mets <- vector()
  cont <- 0
  for (j in 1:length(pos_reaction)){
    if (grepl(gene, humanGEM[reactions$V1[pos_reaction[j]], "GENE.ASSOCIATION"])){
      cont <- cont+1
      gpr[cont] <- humanGEM[reactions$V1[pos_reaction[j]], "GENE.ASSOCIATION"]
      subsystem[cont] <- humanGEM[reactions$V1[pos_reaction[j]], "SUBSYSTEM"]
      reaction[cont] <- humanGEM[reactions$V1[pos_reaction[j]], "EQUATION"]
      
      metabolites <- str_extract_all(
        reaction[cont],
        "(?<=\\s|^)[A-Za-z0-9\\-\\+]+(?: [A-Za-z0-9\\-\\+]+)*(?=\\[)"
      )
      metabolites <- lapply(metabolites, trimws)
      metabolites <- unique(unlist(metabolites))
      metabs <- gsub("^\\+\\s*", "", metabolites)
      metabolites <- unique(metabs)
      a <- sum(metabolites %in% RPMI$V1)
      b <- sum(metabolites %in% DMEM$V1)
      c <- sum(metabolites %in% EMEM$V1)
      d <- sum(metabolites %in% IMDM$V1)
      e <- sum(metabolites %in% McCoy$V1)
      f <- sum(metabolites %in% MEM$V1)
      
      if ((a+b+c+d+e+f)>0){
        
        if (a > 0){
          mets[cont] <- paste0(mets[cont], "_RPMI:", paste(metabolites[metabolites %in% RPMI$V1], collapse = ";"))
        }
        if (b > 0){
          mets[cont] <- paste0(mets[cont], "_DMEM:", paste(metabolites[metabolites %in% DMEM$V1], collapse = ";"))
        }
        if (c > 0){
          mets[cont] <- paste0(mets[cont], "_EMEM:", paste(metabolites[metabolites %in% EMEM$V1], collapse = ";"))
        }
        if (d > 0){
          mets[cont] <- paste0(mets[cont], "_IMDM:", paste(metabolites[metabolites %in% IMDM$V1], collapse = ";"))
        }
        if (e > 0){
          mets[cont] <- paste0(mets[cont], "_McCoy:", paste(metabolites[metabolites %in% McCoy$V1], collapse = ";"))
        }
        if (f > 0){
          mets[cont] <- paste0(mets[cont], "_MEM:", paste(metabolites[metabolites %in% MEM$V1], collapse = ";"))
        }
        
      } else{
        mets[cont] <- NA
      }
      
    }
  }
  
  mets <- gsub("NA_", "", mets)
  if (length(mets)==0){
    mets <- rep("NA", length(subsystem))
  }
  
  df1_final <- data.frame( gene = rep(gene, length(subsystem)), 
                           gene_symbol = rep(genes_index$V2[genes_index$V1 %in% gene], length(subsystem)),
                           reaction = reaction,
                           subsystem = subsystem,
                           gpr = gpr,
                           mets = mets)
  df_w_b_neg <- rbind(df_w_b_neg, df1_final)
  
}


# -------------------------
# EXPORT RESULTS
# -------------------------

wb <- createWorkbook()

gc()
addWorksheet(wb, "w_neg_b_pos")
writeDataTable(wb, "w_neg_b_pos", x = as.data.frame(df_w_neg_b_pos), tableStyle = "TableStyleLight1", rowNames = F)
setColWidths(wb, sheet = "w_neg_b_pos", cols = 1:30, widths = "auto")

addWorksheet(wb, "w_b_neg")
writeDataTable(wb, "w_b_neg", x = as.data.frame(df_w_b_neg), tableStyle = "TableStyleLight1", rowNames = F)
setColWidths(wb, sheet = "w_b_neg", cols = 1:30, widths = "auto")
saveWorkbook(wb, "Results/thresholds_by_reaction.xlsx", overwrite = TRUE)
