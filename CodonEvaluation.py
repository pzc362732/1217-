import torch
import numpy as np
import pandas as pd
from sklearn.metrics import r2_score, mean_squared_error
import os
import warnings

warnings.filterwarnings("ignore")

# 导入自定义模块
from data_prepare import get_species_dataloader, SPECIES_CONFIG, MAX_SEQ_LEN, CODON_PAD_IDX
from SpeciesFinetune import CodonTransformer, TRAIN_CONFIG


# ===================== 评估函数 =====================
def evaluate_species_model(species_name):
    """评估指定物种的微调模型（含密码子偏好特征）"""
    # 1. 加载模型
    model_path = os.path.join(TRAIN_CONFIG["checkpoint_dir"], f"{species_name}_best_model.pth")
    if not os.path.exists(model_path):
        raise FileNotFoundError(f"物种 {species_name} 的模型文件不存在：{model_path}")

    # 加载模型权重
    checkpoint = torch.load(model_path, map_location=TRAIN_CONFIG["device"])
    model = CodonTransformer().to(TRAIN_CONFIG["device"])
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()

    # 2. 加载测试数据（含密码子频率特征）
    _, test_loader = get_species_dataloader(species_name, batch_size=TRAIN_CONFIG["batch_size"])

    # 3. 预测并收集结果
    metrics_true_all = []
    metrics_pred_all = []
    with torch.no_grad():
        for batch in test_loader:
            codon_ids = batch["codon_ids"].to(TRAIN_CONFIG["device"])
            codon_freq_feat = batch["codon_freq_feat"].to(TRAIN_CONFIG["device"])
            metrics_true = batch["metrics"].cpu().numpy()
            metrics_pred = model(codon_ids, codon_freq_feat).cpu().numpy()

            metrics_true_all.append(metrics_true)
            metrics_pred_all.append(metrics_pred)

    # 合并结果
    metrics_true_all = np.concatenate(metrics_true_all, axis=0)
    metrics_pred_all = np.concatenate(metrics_pred_all, axis=0)

    # 4. 计算评估指标（CAI/CSI/TAI/RCF分别计算）
    metrics_names = ["CAI", "CSI", "TAI", "RCF"]
    eval_results = {}
    for idx, metric_name in enumerate(metrics_names):
        true = metrics_true_all[:, idx]
        pred = metrics_pred_all[:, idx]
        eval_results[metric_name] = {
            "MSE": mean_squared_error(true, pred),
            "RMSE": np.sqrt(mean_squared_error(true, pred)),
            "R²": r2_score(true, pred),
            "Mean True": np.mean(true),
            "Mean Pred": np.mean(pred),
            "Std True": np.std(true),
            "Std Pred": np.std(pred)
        }

    # 5. 输出并保存评估结果
    print(f"\n========== 物种 {species_name} 模型评估结果 ==========")
    eval_df = pd.DataFrame(eval_results).T
    print(eval_df.round(4))

    # 保存评估结果到文件
    eval_save_path = os.path.join(TRAIN_CONFIG["checkpoint_dir"], f"{species_name}_eval_results.csv")
    eval_df.to_csv(eval_save_path, index=True, encoding="utf-8")
    print(f"[{species_name}] 评估结果已保存至：{eval_save_path}")

    return eval_results


# ===================== 批量评估所有物种 =====================
def evaluate_all_species():
    """评估所有已训练的5个物种模型，生成汇总报告"""
    all_eval_results = {}
    for species in SPECIES_CONFIG.keys():
        try:
            eval_res = evaluate_species_model(species)
            all_eval_results[species] = eval_res
        except Exception as e:
            print(f"[{species}] 评估失败：{str(e)}")
            continue

    # 生成汇总报告（按R²排序）
    summary_data = []
    for species, res in all_eval_results.items():
        row = {"Species": species}
        for metric in ["CAI", "CSI", "TAI", "RCF"]:
            row[f"{metric}_R²"] = res[metric]["R²"]
            row[f"{metric}_RMSE"] = res[metric]["RMSE"]
        summary_data.append(row)

    summary_df = pd.DataFrame(summary_data)
    # 保存汇总报告
    summary_save_path = os.path.join(TRAIN_CONFIG["checkpoint_dir"], "all_species_eval_summary.csv")
    summary_df.to_csv(summary_save_path, index=False, encoding="utf-8")

    # 打印汇总结果
    print("\n========== 所有物种模型评估汇总（R²） ==========")
    print(summary_df[["Species", "CAI_R²", "CSI_R²", "TAI_R²", "RCF_R²"]].round(4))
    print(f"\n汇总报告已保存至：{summary_save_path}")


# 主函数
if __name__ == "__main__":
    # 可选：评估单个物种
    # evaluate_species_model("Mus musculus")
    # 评估所有5个物种
    evaluate_all_species()