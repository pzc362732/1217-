import torch
import torch.nn as nn
import torch.optim as optim
from tqdm import tqdm
import os
import warnings

warnings.filterwarnings("ignore")

# 导入自定义模块
from data_prepare import get_species_dataloader, SPECIES_CONFIG, MAX_SEQ_LEN, CODON_PAD_IDX


# ===================== 模型定义（整合密码子偏好特征） =====================
class CodonTransformer(nn.Module):
    def __init__(self, vocab_size=65, embed_dim=128, n_heads=4, n_layers=3, dropout=0.1, output_dim=4):
        super().__init__()
        # 1. 密码子嵌入层
        self.codon_embedding = nn.Embedding(vocab_size, embed_dim, padding_idx=CODON_PAD_IDX)
        # 2. 密码子频率特征投影层（将1维频率特征映射到embed_dim维度）
        self.freq_proj = nn.Linear(1, embed_dim)
        # 3. 位置编码层
        self.pos_encoding = nn.Parameter(torch.randn(1, MAX_SEQ_LEN, embed_dim))
        # 4. Transformer Encoder
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=embed_dim, nhead=n_heads, dim_feedforward=embed_dim * 4,
            dropout=dropout, batch_first=True, activation='gelu'
        )
        self.transformer_encoder = nn.TransformerEncoder(encoder_layer, num_layers=n_layers)
        # 5. 输出层（预测CAI/CSI/TAI/RCF）
        self.fc = nn.Sequential(
            nn.Linear(embed_dim * MAX_SEQ_LEN, 512),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(512, output_dim)
        )

    def forward(self, codon_ids, codon_freq_feat):
        """
        前向传播：整合密码子ID嵌入 + 密码子频率特征
        :param codon_ids: [batch_size, max_len] 密码子ID序列
        :param codon_freq_feat: [batch_size, max_len] 密码子频率特征
        """
        # 1. 密码子嵌入 + 位置编码
        codon_embed = self.codon_embedding(codon_ids)  # [batch, max_len, embed_dim]
        # 2. 频率特征投影（扩展维度后投影）
        freq_embed = self.freq_proj(codon_freq_feat.unsqueeze(-1))  # [batch, max_len, embed_dim]
        # 3. 特征融合（嵌入 + 频率 + 位置）
        total_embed = codon_embed + freq_embed + self.pos_encoding
        # 4. Transformer编码
        encoder_out = self.transformer_encoder(total_embed)
        # 5. 展平后预测指标
        flatten_out = encoder_out.flatten(1)
        metrics_pred = self.fc(flatten_out)
        return metrics_pred


# ===================== 训练配置 =====================
TRAIN_CONFIG = {
    "batch_size": 8,
    "lr": 1e-4,
    "epochs": 20,
    "weight_decay": 1e-5,
    "device": torch.device("cuda" if torch.cuda.is_available() else "cpu"),
    "checkpoint_dir": "./species_models",  # 分物种保存模型
    "best_metric": "mse"  # 以MSE最小为最优
}

# 创建模型保存目录
os.makedirs(TRAIN_CONFIG["checkpoint_dir"], exist_ok=True)


# ===================== 训练函数 =====================
def train_single_species(species_name):
    """微调单个物种的CodonTransformer模型（整合密码子偏好）"""
    # 1. 加载数据（含密码子频率特征）
    train_loader, test_loader = get_species_dataloader(species_name, batch_size=TRAIN_CONFIG["batch_size"])

    # 2. 初始化模型
    model = CodonTransformer().to(TRAIN_CONFIG["device"])

    # 3. 损失函数 + 优化器 + 学习率调度器
    criterion = nn.MSELoss()  # 回归任务（预测4个指标）
    optimizer = optim.AdamW(model.parameters(), lr=TRAIN_CONFIG["lr"], weight_decay=TRAIN_CONFIG["weight_decay"])
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=TRAIN_CONFIG["epochs"])

    # 4. 训练循环
    best_loss = float('inf')
    for epoch in range(TRAIN_CONFIG["epochs"]):
        # 训练阶段
        model.train()
        train_loss = 0.0
        pbar = tqdm(train_loader, desc=f"[{species_name}] Epoch {epoch + 1}/{TRAIN_CONFIG['epochs']}")
        for batch in pbar:
            # 加载批次数据（含密码子频率特征）
            codon_ids = batch["codon_ids"].to(TRAIN_CONFIG["device"])
            codon_freq_feat = batch["codon_freq_feat"].to(TRAIN_CONFIG["device"])
            metrics_true = batch["metrics"].to(TRAIN_CONFIG["device"])

            # 前向传播（整合两个特征）
            metrics_pred = model(codon_ids, codon_freq_feat)
            loss = criterion(metrics_pred, metrics_true)

            # 反向传播
            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)  # 梯度裁剪
            optimizer.step()

            # 统计损失
            train_loss += loss.item() * codon_ids.size(0)
            pbar.set_postfix({"train_loss": loss.item()})

        # 验证阶段
        model.eval()
        val_loss = 0.0
        with torch.no_grad():
            for batch in test_loader:
                codon_ids = batch["codon_ids"].to(TRAIN_CONFIG["device"])
                codon_freq_feat = batch["codon_freq_feat"].to(TRAIN_CONFIG["device"])
                metrics_true = batch["metrics"].to(TRAIN_CONFIG["device"])
                metrics_pred = model(codon_ids, codon_freq_feat)
                val_loss += criterion(metrics_pred, metrics_true).item() * codon_ids.size(0)

        # 计算平均损失
        train_loss_avg = train_loss / len(train_loader.dataset)
        val_loss_avg = val_loss / len(test_loader.dataset)

        # 学习率更新
        scheduler.step()

        # 保存最优模型（含物种标识）
        if val_loss_avg < best_loss:
            best_loss = val_loss_avg
            model_path = os.path.join(TRAIN_CONFIG["checkpoint_dir"], f"{species_name}_best_model.pth")
            torch.save({
                "epoch": epoch,
                "model_state_dict": model.state_dict(),
                "optimizer_state_dict": optimizer.state_dict(),
                "best_loss": best_loss,
                "species": species_name,
                "vocab_size": 65,
                "embed_dim": 128
            }, model_path)
            print(f"[{species_name}] 最优模型已保存：{model_path} (Val MSE: {best_loss:.6f})")

        print(f"[{species_name}] Epoch {epoch + 1} | Train Loss: {train_loss_avg:.6f} | Val Loss: {val_loss_avg:.6f}")


# ===================== 批量训练所有物种 =====================
def train_all_species():
    """循环训练所有配置的5个物种"""
    for species in SPECIES_CONFIG.keys():
        print(f"\n========== 开始训练物种：{species} ==========")
        try:
            train_single_species(species)
        except Exception as e:
            print(f"[{species}] 训练失败：{str(e)}")
            continue


# 主函数
if __name__ == "__main__":
    train_all_species()