"""
问题1：基于熵权-TOPSIS的供应商保障能力评价模型
==============================================
赛题：2021年国赛C题 - 生产企业原材料的订购与运输
功能：
  1. 从附件1读取402家供应商的订货量与供货量数据
  2. 计算6个评价指标（3维度 × 2指标）
  3. 熵权法确定客观权重
  4. TOPSIS综合评价与排序
  5. CRITIC权重法交叉验证
  6. 输出前50名最重要供应商
"""

import zipfile
import xml.etree.ElementTree as ET
import numpy as np
import json
import warnings
warnings.filterwarnings('ignore')

# ============================================================
# 第0部分：数据读取
# ============================================================

def parse_xlsx_sheet(filepath, sheet_name):
    """
    使用zipfile+XML解析xlsx文件的单个sheet。
    返回: (header_info, data_matrix, supplier_ids, material_types)
    """
    with zipfile.ZipFile(filepath, 'r') as z:
        # 读取共享字符串表
        with z.open('xl/sharedStrings.xml') as f:
            tree = ET.parse(f)
            ns = {'ns': 'http://schemas.openxmlformats.org/spreadsheetml/2006/main'}
            strings = []
            for si in tree.findall('.//ns:si', ns):
                t = si.find('.//ns:t', ns)
                strings.append(t.text if t is not None and t.text else '')

        # 确定sheet文件名
        # sheet1 = 订货量, sheet2 = 供货量
        with z.open('xl/workbook.xml') as f:
            wb_tree = ET.parse(f)
            wb_ns = {'ns': 'http://schemas.openxmlformats.org/spreadsheetml/2006/main'}
            sheets = wb_tree.findall('.//ns:sheet', wb_ns)

        if sheet_name == 'orders':
            sheet_file = 'xl/worksheets/sheet1.xml'
        else:
            sheet_file = 'xl/worksheets/sheet2.xml'

        with z.open(sheet_file) as f:
            tree = ET.parse(f)
            ns = {'ns': 'http://schemas.openxmlformats.org/spreadsheetml/2006/main'}
            rows = tree.findall('.//ns:row', ns)

        # 解析表头（第1行）
        header = {}
        for c in rows[0].findall('ns:c', ns):
            ref = c.get('r')
            v = c.find('ns:v', ns)
            t = c.get('t', '')
            val = v.text if v is not None else ''
            if t == 's' and val:
                idx = int(val)
                val = strings[idx] if idx < len(strings) else ''
            col_letter = ''.join(ch for ch in ref if ch.isalpha())
            header[col_letter] = val

        # 解析数据行
        supplier_ids = []
        material_types = []
        data = []

        for row in rows[1:]:
            row_data = {}
            row_num = None
            for c in row.findall('ns:c', ns):
                ref = c.get('r')
                v = c.find('ns:v', ns)
                t = c.get('t', '')
                val = v.text if v is not None else ''
                if t == 's' and val:
                    idx = int(val)
                    val = strings[idx] if idx < len(strings) else ''

                col_letter = ''.join(ch for ch in ref if ch.isalpha())
                row_num = int(''.join(ch for ch in ref if ch.isdigit()))

                if col_letter == 'A':
                    row_data['supplier_id'] = val
                elif col_letter == 'B':
                    row_data['material_type'] = val
                else:
                    try:
                        row_data[col_letter] = float(val) if val else 0.0
                    except (ValueError, TypeError):
                        row_data[col_letter] = 0.0

            sid = row_data.get('supplier_id', '')
            if sid and sid.startswith('S'):
                supplier_ids.append(sid)
                material_types.append(row_data.get('material_type', ''))
                # 提取240周的数值数据
                week_values = []
                for k, v in sorted(row_data.items()):
                    if k not in ['supplier_id', 'material_type']:
                        week_values.append(v if isinstance(v, (int, float)) else 0.0)
                # 确保恰好240个值
                if len(week_values) < 240:
                    week_values.extend([0.0] * (240 - len(week_values)))
                data.append(week_values[:240])

        return (supplier_ids, material_types, np.array(data))


def load_all_data():
    """加载订货量和供货量数据"""
    filepath = r'D:\数学建模\C\附件1 近5年402家供应商的相关数据.xlsx'

    print("正在读取订货量数据...")
    ord_ids, ord_types, order_data = parse_xlsx_sheet(filepath, 'orders')
    print(f"  读取到 {len(ord_ids)} 家供应商的订货量数据，形状: {order_data.shape}")

    print("正在读取供货量数据...")
    sup_ids, sup_types, supply_data = parse_xlsx_sheet(filepath, 'supply')
    print(f"  读取到 {len(sup_ids)} 家供应商的供货量数据，形状: {supply_data.shape}")

    # 验证一致性
    assert ord_ids == sup_ids, "订货量和供货量的供应商ID不一致！"
    assert ord_types == sup_types, "订货量和供货量的材料类型不一致！"

    return (ord_ids, ord_types, order_data, supply_data)


# ============================================================
# 第1部分：指标计算
# ============================================================

def compute_indicators(order_data, supply_data, supplier_types):
    """
    对每家供应商计算6个评价指标。

    指标说明：
      I1 - 总供货量 (正向): sum of supply over 240 weeks
      I2 - 峰值供货能力 (正向): 95th percentile of non-zero supply
      I3 - 供货波动率 (正向): 1 - CV of non-zero supply (截断为0)
      I4 - 供货持续性 (正向): proportion of weeks with supply > 0
      I5 - 履约完成率 (正向): sum(min(supply, order)) / sum(order)
      I6 - 供-订相关性 (正向): Pearson correlation between supply and order

    返回: (indicators_matrix, indicator_names)
        indicators_matrix: shape (n_suppliers, 6)
    """
    n = supply_data.shape[0]
    indicators = np.zeros((n, 6))

    for i in range(n):
        s = supply_data[i, :]  # 240周的供货量
        o = order_data[i, :]    # 240周的订货量

        # I1: 总供货量
        I1 = np.sum(s)
        indicators[i, 0] = I1

        # I2: 95%分位供货（非零值）
        s_nz = s[s > 0]
        if len(s_nz) > 0:
            I2 = np.percentile(s_nz, 95)
        else:
            I2 = 0.0
        indicators[i, 1] = I2

        # I3: 1 - CV (非零供货的变异系数)
        if len(s_nz) > 0:
            mu_nz = np.mean(s_nz)
            sigma_nz = np.std(s_nz, ddof=0)
            cv = sigma_nz / mu_nz if mu_nz > 0 else float('inf')
            I3 = max(0.0, 1.0 - cv)  # 截断为0
        else:
            I3 = 0.0
        indicators[i, 2] = I3

        # I4: 供货持续性
        I4 = len(s_nz) / 240.0
        indicators[i, 3] = I4

        # I5: 履约完成率
        total_order = np.sum(o)
        if total_order > 0:
            fulfilled = np.sum(np.minimum(s, o))  # min(s, o) 截断超额供货
            I5 = fulfilled / total_order
        else:
            I5 = 0.0
        indicators[i, 4] = I5

        # I6: Pearson相关性（供-订）
        if np.std(s) > 0 and np.std(o) > 0:
            corr_matrix = np.corrcoef(s, o)
            I6 = max(0.0, corr_matrix[0, 1])  # 截断负相关为0
        else:
            I6 = 0.0
        indicators[i, 5] = I6

    indicator_names = [
        'I1_总供货量',
        'I2_峰值供货能力(P95)',
        'I3_供货波动率(1-CV)',
        'I4_供货持续性',
        'I5_履约完成率',
        'I6_供订相关性'
    ]

    return indicators, indicator_names


# ============================================================
# 第2部分：熵权法 (Entropy Weight Method)
# ============================================================

def entropy_weight(indicators):
    """
    熵权法计算客观权重。

    参数:
        indicators: shape (n, m)，所有指标均为正向指标（已预处理）

    返回:
        weights: shape (m,)，各指标权重
        entropy_values: shape (m,)，各指标信息熵
    """
    n, m = indicators.shape

    # Step 1: 极差标准化（Min-Max）
    x_min = indicators.min(axis=0)
    x_max = indicators.max(axis=0)
    # 避免分母为零
    range_vals = x_max - x_min
    range_vals[range_vals == 0] = 1e-10

    x_norm = (indicators - x_min) / range_vals

    # 确保所有值非负（处理可能的浮点误差）
    x_norm = np.clip(x_norm, 0, 1)

    # Step 2: 计算比重矩阵
    col_sums = x_norm.sum(axis=0)
    col_sums[col_sums == 0] = 1e-10
    p = x_norm / col_sums

    # Step 3: 计算信息熵
    # e_j = -k * sum(p_ij * ln(p_ij)), k = 1/ln(n)
    k = 1.0 / np.log(n)
    entropy_values = np.zeros(m)

    for j in range(m):
        p_col = p[:, j]
        # 只考虑 p > 0 的项
        p_pos = p_col[p_col > 0]
        entropy_values[j] = -k * np.sum(p_pos * np.log(p_pos))

    # Step 4: 计算熵权
    d = 1.0 - entropy_values  # 信息效用值
    d_sum = d.sum()
    if d_sum == 0:
        weights = np.ones(m) / m
    else:
        weights = d / d_sum

    return weights, entropy_values


# ============================================================
# 第3部分：TOPSIS综合评价
# ============================================================

def topsis_evaluate(indicators, weights):
    """
    TOPSIS法综合评价。

    参数:
        indicators: shape (n, m)，原始指标矩阵
        weights: shape (m,)，权重向量

    返回:
        scores: shape (n,)，贴近度 C_i ∈ [0, 1]
        pos_dist: shape (n,)，距正理想解距离
        neg_dist: shape (n,)，距负理想解距离
    """
    n, m = indicators.shape

    # Step 1: 极差标准化
    x_min = indicators.min(axis=0)
    x_max = indicators.max(axis=0)
    range_vals = x_max - x_min
    range_vals[range_vals == 0] = 1e-10
    x_norm = (indicators - x_min) / range_vals

    # Step 2: 加权标准化矩阵
    v = x_norm * weights

    # Step 3: 正理想解和负理想解
    v_pos = np.max(v, axis=0)  # 所有指标均为正向
    v_neg = np.min(v, axis=0)

    # Step 4: 欧氏距离
    pos_dist = np.sqrt(np.sum((v - v_pos) ** 2, axis=1))
    neg_dist = np.sqrt(np.sum((v - v_neg) ** 2, axis=1))

    # Step 5: 相对贴近度
    denom = pos_dist + neg_dist
    denom[denom == 0] = 1e-10
    scores = neg_dist / denom

    return scores, pos_dist, neg_dist, v_pos, v_neg


# ============================================================
# 第4部分：CRITIC权重法（验证用）
# ============================================================

def critic_weight(indicators):
    """
    CRITIC法计算客观权重。
    同时考虑指标的对比强度（标准差）和冲突性（1-相关系数）。

    参数:
        indicators: shape (n, m)

    返回:
        weights: shape (m,)
    """
    n, m = indicators.shape

    # 极差标准化
    x_min = indicators.min(axis=0)
    x_max = indicators.max(axis=0)
    range_vals = x_max - x_min
    range_vals[range_vals == 0] = 1e-10
    x_norm = (indicators - x_min) / range_vals

    # 对比强度：标准差
    std_devs = np.std(x_norm, axis=0, ddof=0)

    # 冲突性：sum(1 - |r_ij|)
    corr_matrix = np.abs(np.corrcoef(x_norm.T))
    conflicts = np.sum(1.0 - corr_matrix, axis=1)

    # 信息量
    info = std_devs * conflicts
    info_sum = info.sum()
    if info_sum == 0:
        weights = np.ones(m) / m
    else:
        weights = info / info_sum

    return weights


# ============================================================
# 第5部分：结果汇总与输出
# ============================================================

def analyze_and_output(supplier_ids, supplier_types, indicators, indicator_names,
                        ent_weights, ent_entropy, topsis_scores,
                        critic_w=None, critic_scores=None):
    """汇总分析结果并输出前50名"""

    n = len(supplier_ids)

    # ---- 排序 ----
    ranking = np.argsort(-topsis_scores)  # 降序

    # ---- 打印权重对比 ----
    print("\n" + "=" * 72)
    print("指标权重对比")
    print("=" * 72)
    print(f"{'指标':<24s} {'熵权法':>10s} {'CRITIC':>10s} {'信息熵':>10s}")
    print("-" * 60)
    for j in range(6):
        cw = critic_w[j] if critic_w is not None else 0.0
        print(f"{indicator_names[j]:<24s} {ent_weights[j]:>10.4f} {cw:>10.4f} {ent_entropy[j]:>10.4f}")

    # ---- 打印前50名 ----
    print("\n" + "=" * 100)
    print("问题1：最重要的50家供应商（熵权-TOPSIS）")
    print("=" * 100)
    print(f"{'排名':<6s} {'供应商ID':<12s} {'类型':<6s} {'贴近度C_i':>10s} "
          f"{'总供货量':>10s} {'P95供货':>10s} {'1-CV':>10s} {'持续性':>10s} {'履约率':>10s} {'相关性':>10s}")
    print("-" * 100)

    top50 = []
    for rank, idx in enumerate(ranking[:50], 1):
        sid = supplier_ids[idx]
        stype = supplier_types[idx]
        score = topsis_scores[idx]
        vals = indicators[idx]
        print(f"{rank:<6d} {sid:<12s} {stype:<6s} {score:>10.4f} "
              f"{vals[0]:>10.1f} {vals[1]:>10.1f} {vals[2]:>10.4f} "
              f"{vals[3]:>10.4f} {vals[4]:>10.4f} {vals[5]:>10.4f}")
        top50.append({
            'rank': rank,
            'supplier_id': sid,
            'type': stype,
            'score': float(score),
            'indicators': {indicator_names[k]: float(vals[k]) for k in range(6)}
        })

    # ---- 类型分布 ----
    type_counts = {'A': 0, 'B': 0, 'C': 0}
    for rank, idx in enumerate(ranking[:50], 1):
        type_counts[supplier_types[idx]] += 1
    print(f"\n前50名类型分布: A={type_counts['A']}, B={type_counts['B']}, C={type_counts['C']}")

    # ---- CRITIC对比 ----
    if critic_scores is not None:
        critic_ranking = np.argsort(-critic_scores)
        overlap = len(set(ranking[:50]) & set(critic_ranking[:50]))
        print(f"\n熵权-TOPSIS 与 CRITIC-TOPSIS 前50名重叠: {overlap}/50 ({100*overlap/50:.1f}%)")

    return top50, ranking


# ============================================================
# 主程序
# ============================================================

def main():
    print("=" * 72)
    print("问题1：熵权-TOPSIS 供应商保障能力评价模型")
    print("2021年国赛C题 - 生产企业原材料的订购与运输")
    print("=" * 72)

    # ---- 加载数据 ----
    supplier_ids, supplier_types, order_data, supply_data = load_all_data()
    n_suppliers = len(supplier_ids)
    print(f"\n数据概览: {n_suppliers}家供应商, 240周数据")
    print(f"类型分布: A={supplier_types.count('A')}, "
          f"B={supplier_types.count('B')}, C={supplier_types.count('C')}")

    # ---- 计算指标 ----
    print("\n正在计算6项评价指标...")
    indicators, indicator_names = compute_indicators(order_data, supply_data, supplier_types)

    # 打印指标统计
    print("\n指标描述性统计：")
    print(f"{'指标':<24s} {'均值':>10s} {'标准差':>10s} {'最小值':>10s} {'最大值':>10s}")
    print("-" * 68)
    for j in range(6):
        print(f"{indicator_names[j]:<24s} {indicators[:, j].mean():>10.2f} "
              f"{indicators[:, j].std():>10.2f} {indicators[:, j].min():>10.2f} "
              f"{indicators[:, j].max():>10.2f}")

    # ---- 熵权法 ----
    print("\n正在计算熵权...")
    ent_weights, ent_entropy = entropy_weight(indicators)

    # ---- TOPSIS ----
    print("正在运行TOPSIS评价...")
    topsis_scores, pos_dist, neg_dist, v_pos, v_neg = topsis_evaluate(indicators, ent_weights)

    # ---- CRITIC对比 ----
    print("正在计算CRITIC权重（验证用）...")
    critic_w = critic_weight(indicators)
    critic_scores, _, _, _, _ = topsis_evaluate(indicators, critic_w)

    # ---- 输出结果 ----
    top50, ranking = analyze_and_output(
        supplier_ids, supplier_types, indicators, indicator_names,
        ent_weights, ent_entropy, topsis_scores,
        critic_w, critic_scores
    )

    # ---- 保存结果 ----
    results = {
        'method': 'Entropy-TOPSIS',
        'supplier_count': n_suppliers,
        'weights': {indicator_names[j]: float(ent_weights[j]) for j in range(6)},
        'entropy_values': {indicator_names[j]: float(ent_entropy[j]) for j in range(6)},
        'top50': top50,
        'all_scores': [float(s) for s in topsis_scores],
        'critic_overlap': len(set(ranking[:50]) & set(np.argsort(-critic_scores)[:50]))
    }

    output_path = r'D:\数学建模\C\problem1_results.json'
    with open(output_path, 'w', encoding='utf-8') as f:
        json.dump(results, f, ensure_ascii=False, indent=2)
    print(f"\n结果已保存至: {output_path}")

    return top50, ranking, indicators, indicator_names, ent_weights


if __name__ == '__main__':
    top50, ranking, indicators, indicator_names, weights = main()
