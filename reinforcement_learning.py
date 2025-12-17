import torch
import os
import numpy as np
import pandas as pd
import re
import math
import subprocess
from data_prepare import (
    SPECIES_CONFIG, load_codon_preference,
    CODON_DICT, MAX_SEQ_LEN, CODON_PAD_IDX
)
from SpeciesFinetune import CodonTransformer, TRAIN_CONFIG

# ===================== 核心配置（可根据需求调整） =====================
# MFE目标范围（越负越好，-600为目标值）
MFE_TARGET_MIN = -600  # 理想最低值
MFE_ACCEPT_MAX = -300  # 可接受最高值
# 候选密码子排序权重（CSI:MFE）
CSI_WEIGHT = 0.7
MFE_WEIGHT = 0.3
# 奖励函数权重
REWARD_WEIGHTS = {
    "CAI": 0.25,
    "CSI": 0.2,
    "TAI": 0.2,
    "RCF": 0.15,
    "MFE": 0.2
}
# 后优化最大替换比例（避免过度修改）
MAX_REPLACE_RATIO = 0.1
# MFE计算配置
MFE_CONFIG = {
    'rnafold_path': r"D:\pzc\ViennaRNA\RNAfold.exe",
    'timeout': 200
}

# ===================== 氨基酸-密码子基础映射 =====================
AMINO_ACID_CODON_MAP = {
    'A': ['GCT', 'GCC', 'GCA', 'GCG'],
    'R': ['CGT', 'CGC', 'CGA', 'CGG', 'AGA', 'AGG'],
    'N': ['AAT', 'AAC'],
    'D': ['GAT', 'GAC'],
    'C': ['TGT', 'TGC'],
    'Q': ['CAA', 'CAG'],
    'E': ['GAA', 'GAG'],
    'G': ['GGT', 'GGC', 'GGA', 'GGG'],
    'H': ['CAT', 'CAC'],
    'I': ['ATT', 'ATC', 'ATA'],
    'L': ['TTG', 'TTA', 'CTT', 'CTC', 'CTA', 'CTG'],
    'K': ['AAA', 'AAG'],
    'M': ['ATG'],
    'F': ['TTT', 'TTC'],
    'P': ['CCT', 'CCC', 'CCA', 'CCG'],
    'S': ['TCT', 'TCC', 'TCA', 'TCG', 'AGT', 'AGC'],
    'T': ['ACT', 'ACC', 'ACA', 'ACG'],
    'W': ['TGG'],
    'Y': ['TAT', 'TAC'],
    'V': ['GTT', 'GTC', 'GTA', 'GTG'],
    '*': ['TAA', 'TAG', 'TGA']
}


# ===================== 1. 参考程序指标计算函数（完整保留） =====================
def load_codon_table(file_path: str):
    if not os.path.exists(file_path):
        raise FileNotFoundError(f"密码子表格文件不存在: {file_path}")

    try:
        df = pd.read_excel(file_path)
    except Exception as e:
        raise RuntimeError(f"读取密码子表格失败: {str(e)}")

    required_cols = ['name', 'condon', 'CSI', 'TAI', 'CAI']
    if not set(required_cols).issubset(df.columns):
        raise ValueError(f"密码子表格缺少必要列，需包含: {required_cols}")

    codon_map = {}
    host_codon_freq = {}
    for _, row in df.iterrows():
        try:
            aa = row['name'].strip()
            codon = row['condon'].strip()
            cai = float(row['CAI'])
            tai = float(row['TAI'])
            csi = float(row['CSI'])
        except (KeyError, ValueError, TypeError) as e:
            raise RuntimeError(f"解析密码子表格行失败: {str(e)}")

        if aa not in codon_map:
            codon_map[aa] = []
        codon_map[aa].append({
            'codon': codon,
            'cai': cai,
            'tai': tai,
            'csi': csi
        })
        host_codon_freq[codon] = csi

    return codon_map, host_codon_freq


def calculate_mfe_with_rnafold(sequence: str) -> float:
    rna_seq = sequence.strip().upper().replace('T', 'U')
    rna_seq = re.sub(r'[^ACGU]', '', rna_seq)
    if len(rna_seq) < 3:
        return 0.0

    try:
        cmd = [MFE_CONFIG['rnafold_path'], "--noPS"]
        process = subprocess.Popen(
            cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True
        )
        stdout, stderr = process.communicate(input=rna_seq, timeout=MFE_CONFIG['timeout'])

        if process.returncode == 0 and stdout:
            mfe_match = re.search(r'\(\s*(-?\d+\.\d+)\s*\)', stdout)
            if mfe_match:
                return float(mfe_match.group(1))
        return 0.0

    except subprocess.TimeoutExpired:
        return 0.0
    except Exception as e:
        print(f"MFE计算异常: {str(e)}")
        return 0.0


def calculate_rcf(csi_value: float) -> int:
    return 1 if csi_value < 0.3 else 0


def calculate_csi_like_cai(target_mrna: str, codon_info: dict) -> float:
    if not target_mrna or len(target_mrna) < 3:
        return 0.0

    mrna_rna = target_mrna.replace('T', 'U')
    codons = [mrna_rna[j:j + 3] for j in range(0, len(mrna_rna), 3) if j + 3 <= len(mrna_rna)]

    if not codons:
        return 0.0

    csi_sum_log = 0.0
    count = 0

    for codon in codons:
        if codon in codon_info:
            c_csi = codon_info[codon]['csi']
            if c_csi > 0:
                csi_sum_log += math.log(c_csi)
                count += 1
        else:
            csi_sum_log += math.log(0.1)
            count += 1

    if count > 0:
        csi_avg = math.exp(csi_sum_log / count) if csi_sum_log != 0 else 0.0
    else:
        csi_avg = 0.0

    return csi_avg


def calculate_four_metrics(mrna_sequence: str, aa_sequence: str, codon_info: dict, host_codon_freq: dict) -> dict:
    if not mrna_sequence:
        return {'cai': 0.0, 'tai': 0.0, 'rcf': 0, 'csi': 0.0, 'combined_score': 0.0, 'length': 0}

    mrna_rna = mrna_sequence.replace('T', 'U')
    codons = [mrna_rna[j:j + 3] for j in range(0, len(mrna_rna), 3) if j + 3 <= len(mrna_rna)]
    aa_len = len(aa_sequence)

    if len(codons) != aa_len:
        print(f"警告: 密码子数量({len(codons)})与氨基酸序列长度({aa_len})不匹配")

    cai_sum_log = 0.0
    tai_sum_log = 0.0
    rcf_count = 0
    count = 0

    for codon in codons:
        if codon in codon_info:
            c_cai = codon_info[codon]['cai']
            c_tai = codon_info[codon]['tai']
            c_csi = codon_info[codon]['csi']

            cai_sum_log += math.log(c_cai) if c_cai > 0 else 0
            tai_sum_log += math.log(c_tai) if c_tai > 0 else 0
            rcf_count += calculate_rcf(c_csi)
            count += 1
        else:
            rcf_count += 1

    if count > 0:
        cai_avg = math.exp(cai_sum_log / count) if cai_sum_log != 0 else 0.0
        tai_avg = math.exp(tai_sum_log / count) if tai_sum_log != 0 else 0.0
    else:
        cai_avg = 0.0
        tai_avg = 0.0

    csi_val = calculate_csi_like_cai(mrna_sequence, codon_info)
    combined_score = (cai_avg + tai_avg + csi_val) / 3 if count > 0 else 0.0

    cai_avg = max(0.0, min(1.0, cai_avg))
    tai_avg = max(0.0, min(1.0, tai_avg))
    csi_val = max(0.0, min(1.0, csi_val))

    return {
        'cai': round(cai_avg, 4),
        'tai': round(tai_avg, 4),
        'rcf': rcf_count,
        'csi': round(csi_val, 4),
        'combined_score': round(combined_score, 4),
        'length': len(mrna_sequence)
    }


def dna_to_amino_acid(dna_sequence: str, codon_map: dict) -> str:
    codon_to_aa = {}
    for aa, codons in codon_map.items():
        for codon_info in codons:
            codon_rna = codon_info['codon'].replace('T', 'U')
            codon_to_aa[codon_rna] = aa

    mrna_seq = dna_sequence.upper().replace('T', 'U')
    amino_acids = []

    for i in range(0, len(mrna_seq), 3):
        codon = mrna_seq[i:i + 3]
        if len(codon) == 3:
            amino_acids.append(codon_to_aa.get(codon, 'X'))

    return ''.join(amino_acids)


def calculate_sequence_metrics(dna_sequence: str, codon_table_path: str) -> dict:
    codon_map, host_codon_freq = load_codon_table(codon_table_path)

    codon_info = {}
    for aa in codon_map:
        for c in codon_map[aa]:
            codon_rna = c['codon'].replace('T', 'U')
            codon_info[codon_rna] = {
                'cai': c['cai'],
                'tai': c['tai'],
                'csi': c['csi']
            }

    aa_sequence = dna_to_amino_acid(dna_sequence, codon_map)
    four_metrics = calculate_four_metrics(dna_sequence, aa_sequence, codon_info, host_codon_freq)
    mfe_value = calculate_mfe_with_rnafold(dna_sequence)

    return {
        'sequence': dna_sequence,
        'amino_acid_sequence': aa_sequence,
        'cai': four_metrics['cai'],
        'tai': four_metrics['tai'],
        'rcf': four_metrics['rcf'],
        'csi': four_metrics['csi'],
        'mfe': round(mfe_value, 2),
        'length': four_metrics['length'],
        'aa_length': len(aa_sequence)
    }


# ===================== 2. 模型加载与预测函数 =====================
def _load_tuned_model(species_name):
    model_path = os.path.join(TRAIN_CONFIG['checkpoint_dir'], f"{species_name}_best_model.pth")
    if not os.path.exists(model_path):
        raise FileNotFoundError(f"物种{species_name}的模型不存在：{model_path}")

    model = CodonTransformer().to(TRAIN_CONFIG["device"])
    checkpoint = torch.load(model_path, map_location=TRAIN_CONFIG["device"])
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()
    return model


def _codon_seq_to_model_input(codon_seq, codon_freq, device):
    codon_ids = [CODON_DICT.get(c, CODON_PAD_IDX) for c in codon_seq]
    if len(codon_ids) > MAX_SEQ_LEN:
        codon_ids = codon_ids[:MAX_SEQ_LEN]
    else:
        codon_ids += [CODON_PAD_IDX] * (MAX_SEQ_LEN - len(codon_ids))
    codon_ids = torch.tensor(codon_ids, dtype=torch.long).unsqueeze(0).to(device)

    codon_freq_feat = [codon_freq.get(c, 0.0) for c in codon_seq[:MAX_SEQ_LEN]]
    if len(codon_freq_feat) < MAX_SEQ_LEN:
        codon_freq_feat += [0.0] * (MAX_SEQ_LEN - len(codon_freq_feat))
    codon_freq_feat = torch.tensor(codon_freq_feat, dtype=torch.float32).unsqueeze(0).to(device)

    return codon_ids, codon_freq_feat


def predict_metrics_by_model(model, codon_seq, codon_freq, device):
    codon_ids, codon_freq_feat = _codon_seq_to_model_input(codon_seq, codon_freq, device)
    with torch.no_grad():
        metrics = model(codon_ids, codon_freq_feat).squeeze(0).cpu().numpy()
    metrics = [max(0.0, min(1.0, m)) for m in metrics]
    return {
        "CAI": metrics[0],
        "CSI": metrics[1],
        "TAI": metrics[2],
        "RCF_ratio": metrics[3]
    }


# ===================== 3. 物种优化器核心类（MFE优化核心） =====================
class SpeciesCodonOptimizer:
    def __init__(self, species_name, top_k_codon=2, beam_size=3):
        self.species_name = species_name
        self.device = TRAIN_CONFIG["device"]
        self.top_k_codon = top_k_codon
        self.beam_size = beam_size

        if species_name not in SPECIES_CONFIG:
            raise ValueError(f"不支持的物种：{species_name}，可选：{list(SPECIES_CONFIG.keys())}")

        # 加载基础数据
        self.codon_table_path = SPECIES_CONFIG[species_name]["codon_table"]
        self.codon_freq = load_codon_preference(species_name)
        self.model = _load_tuned_model(species_name)

    def _normalize_mfe(self, mfe_value):
        """MFE归一化到[0,1]（越负得分越高）"""
        if mfe_value <= MFE_TARGET_MIN:
            return 1.0
        elif mfe_value >= MFE_ACCEPT_MAX:
            return 0.0
        else:
            return (MFE_TARGET_MIN - mfe_value) / (MFE_TARGET_MIN - MFE_ACCEPT_MAX)

    def _get_aa_candidate_codons(self, ref_aa_seq=""):
        """候选密码子按CSI+MFE双维度排序"""
        aa_candidates = {}
        for aa, codons in AMINO_ACID_CODON_MAP.items():
            codon_scores = []
            for codon in codons:
                # 1. CSI得分
                csi_score = self.codon_freq.get(codon, 0.0)

                # 2. MFE得分（上下文感知）
                if ref_aa_seq and aa in ref_aa_seq:
                    aa_idx = ref_aa_seq.index(aa)
                    prev_aa = ref_aa_seq[aa_idx - 1] if aa_idx > 0 else 'M'
                    next_aa = ref_aa_seq[aa_idx + 1] if aa_idx < len(ref_aa_seq) - 1 else 'G'
                    prev_codon = AMINO_ACID_CODON_MAP[prev_aa][0] if prev_aa in AMINO_ACID_CODON_MAP else 'ATG'
                    next_codon = AMINO_ACID_CODON_MAP[next_aa][0] if next_aa in AMINO_ACID_CODON_MAP else 'GGA'
                    context_seq = prev_codon + codon + next_codon
                    mfe = calculate_mfe_with_rnafold(context_seq)
                    mfe_score = self._normalize_mfe(mfe)
                else:
                    mfe_score = 0.5  # 无上下文默认得分

                # 3. 综合得分
                total_score = CSI_WEIGHT * csi_score + MFE_WEIGHT * mfe_score
                codon_scores.append((codon, total_score, csi_score, mfe))

            # 排序并取前top_k
            codon_scores.sort(key=lambda x: x[1], reverse=True)
            top_codons = [codon for codon, _, _, _ in codon_scores[:self.top_k_codon]]

            # 调试信息
            print(f"\n【调试】{aa}的候选密码子：{top_codons}")
            for codon, score, csi, mfe in codon_scores[:self.top_k_codon]:
                print(f"  {codon} → CSI={csi:.4f}, MFE={mfe:.2f}, 综合得分={score:.4f}")

            aa_candidates[aa] = top_codons
        return aa_candidates

    def _calculate_reward(self, model_metrics, seq_len, dna_seq):
        """含MFE的奖励函数"""
        # 1. MFE奖励
        mfe_value = calculate_mfe_with_rnafold(dna_seq)
        mfe_reward = self._normalize_mfe(mfe_value)

        # 2. RCF奖励（比例越小越好）
        rcf_reward = 1 - min(1.0, model_metrics["RCF_ratio"])

        # 3. 基础指标奖励
        base_reward = (
                REWARD_WEIGHTS["CAI"] * model_metrics["CAI"] +
                REWARD_WEIGHTS["CSI"] * model_metrics["CSI"] +
                REWARD_WEIGHTS["TAI"] * model_metrics["TAI"] +
                REWARD_WEIGHTS["RCF"] * rcf_reward
        )

        # 4. 总奖励
        total_reward = base_reward + REWARD_WEIGHTS["MFE"] * mfe_reward
        return round(total_reward, 4)

    def verify_mfe_calculation(self, dna_seq):
        """验证MFE计算准确性"""
        rna_seq = dna_seq.replace('T', 'U')
        cmd = [MFE_CONFIG['rnafold_path'], "--noPS", "--verbose"]
        process = subprocess.Popen(
            cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True
        )
        stdout, stderr = process.communicate(input=rna_seq, timeout=MFE_CONFIG['timeout'])

        print(f"\n【MFE验证】RNAfold完整输出：\n{stdout}")
        if stderr:
            print(f"【MFE验证】错误信息：{stderr}")

        mfe_match = re.search(r'\(\s*(-?\d+\.\d+)\s*\)', stdout)
        if mfe_match:
            return float(mfe_match.group(1))
        else:
            raise RuntimeError("MFE解析失败，检查RNAfold输出格式")

    def post_optimize_mfe(self, dna_seq, aa_seq):
        """MFE后优化：局部替换密码子提升MFE绝对值"""
        # 1. 拆分密码子
        codons = [dna_seq[i:i + 3] for i in range(0, len(dna_seq), 3)]
        if len(codons) != len(aa_seq):
            print("密码子与氨基酸长度不匹配，跳过MFE后优化")
            return dna_seq

        # 2. 基准指标
        original_metrics = calculate_sequence_metrics(dna_seq, self.codon_table_path)
        original_cai = original_metrics['cai']
        original_csi = original_metrics['csi']
        original_mfe = original_metrics['mfe']
        print(f"\n【MFE后优化】基准指标 - CAI={original_cai}, CSI={original_csi}, MFE={original_mfe}")

        # 3. 替换限制
        max_replace = int(len(codons) * MAX_REPLACE_RATIO)
        replace_count = 0
        optimized_codons = codons.copy()

        # 4. 遍历替换
        for i, (codon, aa) in enumerate(zip(codons, aa_seq)):
            if replace_count >= max_replace:
                break
            if aa not in AMINO_ACID_CODON_MAP or len(AMINO_ACID_CODON_MAP[aa]) <= 1:
                continue

            # 尝试同氨基酸的其他密码子
            for alt_codon in AMINO_ACID_CODON_MAP[aa]:
                if alt_codon == codon:
                    continue

                temp_codons = optimized_codons.copy()
                temp_codons[i] = alt_codon
                temp_dna = ''.join(temp_codons)
                temp_metrics = calculate_sequence_metrics(temp_dna, self.codon_table_path)

                # 替换条件：MFE更负，且CAI/CSI下降≤5%
                if (temp_metrics['mfe'] < original_mfe and
                        temp_metrics['cai'] >= original_cai * 0.95 and
                        temp_metrics['csi'] >= original_csi * 0.95):
                    optimized_codons[i] = alt_codon
                    original_mfe = temp_metrics['mfe']
                    replace_count += 1
                    print(f"  替换位置{i}：{codon}→{alt_codon} | MFE从{original_mfe:.2f}→{temp_metrics['mfe']:.2f}")
                    break

        # 5. 最终序列
        optimized_dna = ''.join(optimized_codons)
        final_metrics = calculate_sequence_metrics(optimized_dna, self.codon_table_path)
        print(f"\n【MFE后优化完成】原始MFE={original_metrics['mfe']:.2f} → 优化后MFE={final_metrics['mfe']:.2f}")
        print(
            f"【MFE后优化完成】最终指标 - CAI={final_metrics['cai']}, CSI={final_metrics['csi']}, RCF={final_metrics['rcf']}")
        return optimized_dna

    def optimize_sequence(self, amino_seq):
        """核心优化流程"""
        # 1. 预处理
        amino_seq_filtered = [aa for aa in amino_seq if aa != '*']
        if not amino_seq_filtered:
            raise ValueError("氨基酸序列为空")

        # 2. 生成双维度候选密码子
        self.aa_candidate_codons = self._get_aa_candidate_codons(amino_seq_filtered)

        # 3. Beam Search
        beam = [([], 0.0)]
        for idx, aa in enumerate(amino_seq_filtered):
            new_beam = []
            for current_codon_seq, current_reward in beam:
                for codon in self.aa_candidate_codons[aa]:
                    new_codon_seq = current_codon_seq + [codon]
                    new_dna_seq = ''.join(new_codon_seq)
                    # 模型预测+奖励计算
                    model_metrics = predict_metrics_by_model(self.model, new_codon_seq, self.codon_freq, self.device)
                    new_reward = self._calculate_reward(model_metrics, len(new_codon_seq), new_dna_seq)
                    new_beam.append((new_codon_seq, new_reward))
            # 保留最优序列
            new_beam.sort(key=lambda x: x[1], reverse=True)
            beam = new_beam[:self.beam_size]
            print(f"\n【调试】处理氨基酸{aa}（第{idx + 1}/{len(amino_seq_filtered)}）后，最优奖励：{beam[0][1]}")

        # 4. Beam Search最优序列
        best_codon_seq, best_reward = beam[0]
        best_dna_seq = ''.join(best_codon_seq)
        print(f"\n【Beam Search完成】最优序列奖励={best_reward}，DNA长度={len(best_dna_seq)}")

        # 5. MFE后优化
        optimized_dna_seq = self.post_optimize_mfe(best_dna_seq, amino_seq_filtered)

        # 6. 验证MFE并计算最终指标
        verified_mfe = self.verify_mfe_calculation(optimized_dna_seq)
        final_metrics = calculate_sequence_metrics(optimized_dna_seq, self.codon_table_path)
        final_metrics['mfe'] = verified_mfe  # 替换为验证后的MFE

        # 7. 结果封装
        return {
            "species": self.species_name,
            "input_amino_sequence": ''.join(amino_seq),
            "optimized_dna_sequence": optimized_dna_seq,
            "calculated_metrics": {
                "CAI": final_metrics['cai'],
                "TAI": final_metrics['tai'],
                "RCF": final_metrics['rcf'],
                "CSI": final_metrics['csi'],
                "MFE": final_metrics['mfe']
            },
            "beam_search_reward": best_reward,
            "sequence_info": {
                "dna_length": final_metrics['length'],
                "amino_acid_length": final_metrics['aa_length']
            },
            "optimization_strategy": "Beam Search(CSI+MFE) + MFE后优化 + 指标公式计算"
        }


# ===================== 4. 便捷调用与结果保存 =====================
def get_optimized_dna(species_name, amino_seq):
    try:
        optimizer = SpeciesCodonOptimizer(species_name)
        return optimizer.optimize_sequence(amino_seq)
    except Exception as e:
        import traceback
        print(f"优化失败：{traceback.format_exc()}")
        return {"error": str(e), "status": "failed"}


def save_result(result, output_dir="./model_based_optimization"):
    if "error" in result:
        print("保存失败：结果含错误")
        return

    os.makedirs(output_dir, exist_ok=True)
    species_name = result["species"].replace(" ", "_")
    save_path = os.path.join(output_dir, f"{species_name}_model_optimized.xlsx")

    data = {
        "物种": [result["species"]],
        "输入氨基酸序列": [result["input_amino_sequence"]],
        "优化后DNA序列": [result["optimized_dna_sequence"]],
        "CAI（公式计算）": [result["calculated_metrics"]["CAI"]],
        "TAI（公式计算）": [result["calculated_metrics"]["TAI"]],
        "RCF（稀有密码子数）": [result["calculated_metrics"]["RCF"]],
        "CSI（公式计算）": [result["calculated_metrics"]["CSI"]],
        "MFE（kcal/mol）": [result["calculated_metrics"]["MFE"]],
        "DNA长度": [result["sequence_info"]["dna_length"]],
        "氨基酸长度": [result["sequence_info"]["amino_acid_length"]],
        "Beam Search奖励": [result["beam_search_reward"]]
    }
    df = pd.DataFrame(data)
    df.to_excel(save_path, index=False, engine="openpyxl")
    print(f"\n结果保存至：{os.path.abspath(save_path)}")
    return save_path


# ===================== 5. 主运行函数 =====================
if __name__ == "__main__":
    # 配置目标物种和氨基酸序列
    TARGET_SPECIES = "Mus musculus"
    TARGET_AMINO_SEQ = "MELLILKANAITTILTAVTFCFASGQNITEEFYQSTCSAVSKGYLSALRTGWYTSVITIELSNIKENKCNGTDAKVKLIKQELDKYKNAVTELQLLMQSTPATGSGSAICSGVAVCKVLHLEGEVNKIKSALLSTNKAVVSLSNGVSVLTFKVLDLKNYIDKQLLPILNKQSCSISNIETVIEFQQKNNRLLEITREFSVNAGVTTPVSTYMLTNSELLSLINDMPITNDQKKLMSNNVQIVRQQSYSIMCIIKEEVLAYVVQLPLYGVIDTPCWKLHTSPLCTTNTKEGSNICLTRTDRGWYCDNAGSVSFFPQAETCKVQSNRVFCDTMNSRTLPSEVNLCNVDIFNPKYDCKIMTSKTDVSSSVITSLGAIVSCYGKTKCTASNKNRGIIKTFSNGCDYVSNKGVDTVSVGNTLYCVNKQEGKSLYVKGEPIINFYDPLVFPSDEFDASISQVNEKINQSLAFIRKSDELLHNVNAGKSTTNIMITTIIIVIIVILLSLIAVGLLLY"  # 可替换为你的长序列

    # 执行优化
    print(f"===== 开始优化{TARGET_SPECIES}密码子序列 =====")
    result = get_optimized_dna(TARGET_SPECIES, TARGET_AMINO_SEQ)

    # 输出结果
    if "error" in result:
        print(f"优化失败：{result['error']}")
    else:
        print("\n" + "=" * 60)
        print("最终优化结果")
        print("=" * 60)
        print(f"物种：{result['species']}")
        print(f"优化后DNA长度：{result['sequence_info']['dna_length']} bp")
        print(f"氨基酸长度：{result['sequence_info']['amino_acid_length']}")
        print("\n📊 真实计算指标：")
        print(f"  CAI（密码子适应指数）：{result['calculated_metrics']['CAI']:.4f}")
        print(f"  TAI（tRNA适应指数）：{result['calculated_metrics']['TAI']:.4f}")
        print(f"  RCF（稀有密码子数量）：{result['calculated_metrics']['RCF']}")
        print(f"  CSI（密码子使用相似性）：{result['calculated_metrics']['CSI']:.4f}")
        print(f"  MFE（最小自由能）：{result['calculated_metrics']['MFE']:.2f} kcal/mol")

        # 保存结果
        save_result(result)