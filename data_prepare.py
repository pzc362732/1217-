import pandas as pd
import numpy as np
import torch
import os
from torch.utils.data import Dataset, DataLoader
from sklearn.model_selection import train_test_split
import re

# ===================== 物种配置（修正密码子表路径+适配列名） =====================
SPECIES_CONFIG = {
    "Arabidopsis thaliana": {
        "train_data": r"D:\pzc\Pycharm\pzcpycharm\PythonProject2\rawdata\weitiaodata\Arabidopsis_thaliana_top10_CSI_sequences_metrics.xlsx",
        "codon_table": r"D:\pzc\Pycharm\pzcpycharm\PythonProject2\rawdata\weitiaodata\condonuse\ninanjiecondonusetable.xlsx"
    },
    "Homo sapiens": {
        "train_data": r"D:\pzc\Pycharm\pzcpycharm\PythonProject2\rawdata\weitiaodata\HOMO_top10_CSI_sequences_metrics.xlsx",
        "codon_table": r"D:\pzc\Pycharm\pzcpycharm\PythonProject2\rawdata\weitiaodata\condonuse\homocondonusetable.xlsx"
    },
    "Mus musculus": {
        "train_data": r"D:\pzc\Pycharm\pzcpycharm\PythonProject2\rawdata\weitiaodata\MUS_top10_CSI_sequences_metrics.xlsx",
        "codon_table": r"D:\pzc\Pycharm\pzcpycharm\PythonProject2\rawdata\weitiaodata\condonuse\Muscondonusetable.xlsx"
    },
    "Saccharomyces cerevisiae": {
        "train_data": r"D:\pzc\Pycharm\pzcpycharm\PythonProject2\rawdata\weitiaodata\Saccharomyces_cerevisiae_top10_CSI_sequences_metrics.xlsx",
        "codon_table": r"D:\pzc\Pycharm\pzcpycharm\PythonProject2\rawdata\weitiaodata\condonuse\niangjiucondonusetable.xlsx"
    },
    "Danio rerio": {
        "train_data": r"D:\pzc\Pycharm\pzcpycharm\PythonProject2\rawdata\weitiaodata\Danio_rerio_top10_CSI_sequences_metrics.xlsx",
        "codon_table": r"D:\pzc\Pycharm\pzcpycharm\PythonProject2\rawdata\weitiaodata\condonuse\Daniocondonusetable.xlsx"
    }
}

# 密码子字典（64种标准密码子 + PAD标识）
CODON_DICT = {
    'TTT': 0, 'TTC': 1, 'TTA': 2, 'TTG': 3, 'TCT': 4, 'TCC': 5, 'TCA': 6, 'TCG': 7,
    'TAT': 8, 'TAC': 9, 'TAA': 10, 'TAG': 11, 'TGT': 12, 'TGC': 13, 'TGA': 14, 'TGG': 15,
    'CTT': 16, 'CTC': 17, 'CTA': 18, 'CTG': 19, 'CCT': 20, 'CCC': 21, 'CCA': 22, 'CCG': 23,
    'CAT': 24, 'CAC': 25, 'CAA': 26, 'CAG': 27, 'CGT': 28, 'CGC': 29, 'CGA': 30, 'CGG': 31,
    'ATT': 32, 'ATC': 33, 'ATA': 34, 'ATG': 35, 'ACT': 36, 'ACC': 37, 'ACA': 38, 'ACG': 39,
    'AAT': 40, 'AAC': 41, 'AAA': 42, 'AAG': 43, 'AGT': 44, 'AGC': 45, 'AGA': 46, 'AGG': 47,
    'GTT': 48, 'GTC': 49, 'GTA': 50, 'GTG': 51, 'GCT': 52, 'GCC': 53, 'GCA': 54, 'GCG': 55,
    'GAT': 56, 'GAC': 57, 'GAA': 58, 'GAG': 59, 'GGT': 60, 'GGC': 61, 'GGA': 62, 'GGG': 63
}
CODON_PAD_IDX = 64  # 填充标识
MAX_SEQ_LEN = 512  # 密码子序列最大长度


# ===================== 密码子偏好特征加载（适配你的表结构） =====================
def load_codon_preference(species_name):
    """
    加载指定物种的密码子喜好表（适配你的列名：`condon`=密码子，`CSI`=频率/偏好度）
    """
    codon_table_path = SPECIES_CONFIG[species_name]["codon_table"]
    if not os.path.exists(codon_table_path):
        raise FileNotFoundError(f"物种 {species_name} 的密码子表不存在：{codon_table_path}")

    # 读取密码子表（适配你的列名）
    df = pd.read_excel(codon_table_path)

    # 核心修改：适配你的表列名（`condon`=密码子列，`CSI`=偏好度列）
    required_cols = ["condon", "CSI"]
    if not all(col in df.columns for col in required_cols):
        raise ValueError(
            f"物种 {species_name} 的密码子表缺少必要列！需包含：{required_cols}\n当前表列：{list(df.columns)}"
        )

    # 清洗数据：密码子转大写，去除空值
    df = df.dropna(subset=["condon", "CSI"])
    df["condon"] = df["condon"].str.strip().str.upper()  # 密码子转大写，匹配CODON_DICT

    # 构建密码子-偏好度映射（用CSI作为偏好指标）
    codon_freq = dict(zip(df["condon"], df["CSI"].astype(float)))

    # 填充缺失密码子的偏好度为0
    for codon in CODON_DICT.keys():
        if codon not in codon_freq:
            codon_freq[codon] = 0.0
    return codon_freq


# ===================== 数据集类（整合密码子偏好特征） =====================
class CodonDataset(Dataset):
    def __init__(self, df, species_name, max_len=MAX_SEQ_LEN):
        self.df = df
        self.species_name = species_name
        self.max_len = max_len
        # 核心特征：DNA序列 + 4个指标
        self.dna_seqs = self.df['dna'].values
        self.metrics = self.df[['CAI', 'CSI', 'TAI', 'RCF']].values.astype(np.float32)
        # 加载物种特异性密码子偏好
        self.codon_freq = load_codon_preference(species_name)

    def __len__(self):
        return len(self.dna_seqs)

    def _codon_encoding(self, dna_seq):
        """DNA序列转密码子ID + 密码子频率特征"""
        # 1. 清洗序列：仅保留ATCG，去除无关字符
        dna_seq = re.sub(r'[^ATCG]', '', dna_seq.strip().upper())
        # 2. 按3个碱基切分密码子
        codons = [dna_seq[i:i + 3] for i in range(0, len(dna_seq), 3) if len(dna_seq[i:i + 3]) == 3]
        # 3. 密码子ID编码（截断/填充）
        codon_ids = [CODON_DICT.get(codon, CODON_PAD_IDX) for codon in codons]
        if len(codon_ids) > self.max_len:
            codon_ids = codon_ids[:self.max_len]
        else:
            codon_ids += [CODON_PAD_IDX] * (self.max_len - len(codon_ids))
        # 4. 密码子频率特征（与密码子ID长度一致）
        codon_freq_feat = [self.codon_freq.get(codon, 0.0) for codon in codons[:self.max_len]]
        if len(codon_freq_feat) < self.max_len:
            codon_freq_feat += [0.0] * (self.max_len - len(codon_freq_feat))

        return (
            torch.tensor(codon_ids, dtype=torch.long),
            torch.tensor(codon_freq_feat, dtype=torch.float32)
        )

    def __getitem__(self, idx):
        dna_seq = self.dna_seqs[idx]
        codon_ids, codon_freq_feat = self._codon_encoding(dna_seq)
        metrics = torch.tensor(self.metrics[idx], dtype=torch.float32)

        return {
            "species": self.species_name,
            "codon_ids": codon_ids,
            "codon_freq_feat": codon_freq_feat,  # 新增密码子偏好特征
            "metrics": metrics,
            "raw_dna": dna_seq
        }


# ===================== 数据加载函数 =====================
def load_species_data(species_name, test_size=0.2, random_state=42):
    """加载指定物种的数据集并拆分训练/测试集"""
    if species_name not in SPECIES_CONFIG:
        raise ValueError(f"不支持的物种：{species_name}，可选物种：{list(SPECIES_CONFIG.keys())}")

    # 读取训练数据
    train_data_path = SPECIES_CONFIG[species_name]["train_data"]
    df = pd.read_excel(train_data_path)

    # 数据清洗：过滤无效DNA序列 + 缺失指标的行
    df = df[df['dna'].str.match('^[ATCG]+$', na=False)]
    df = df.dropna(subset=['CAI', 'CSI', 'TAI', 'RCF'])
    # 添加物种列（方便追踪）
    df['species'] = species_name

    # 拆分训练/测试集
    train_df, test_df = train_test_split(df, test_size=test_size, random_state=random_state)
    return train_df, test_df


def get_species_dataloader(species_name, batch_size=8, max_len=MAX_SEQ_LEN):
    """获取指定物种的DataLoader（含密码子偏好特征）"""
    train_df, test_df = load_species_data(species_name)
    train_dataset = CodonDataset(train_df, species_name, max_len)
    test_dataset = CodonDataset(test_df, species_name, max_len)

    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True, num_workers=0)
    test_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False, num_workers=0)
    return train_loader, test_loader


# 测试数据加载（可选）
if __name__ == "__main__":
    for species in SPECIES_CONFIG.keys():
        try:
            train_loader, test_loader = get_species_dataloader(species)
            print(f"物种 {species} 训练集批次：{len(train_loader)}，测试集批次：{len(test_loader)}")
            batch = next(iter(train_loader))
            print(f"密码子ID形状：{batch['codon_ids'].shape}")
            print(f"密码子频率特征形状：{batch['codon_freq_feat'].shape}")
        except Exception as e:
            print(f"物种 {species} 数据加载失败：{str(e)}")