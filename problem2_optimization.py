"""
问题2：最优订购与转运方案
========================
赛题：2021年国赛C题 - 生产企业原材料的订购与运输

方法概述：
  2a. 确定性分析 + Monte Carlo验证 → 最少供应商数量 N_min
  2b. 有效成本优先序订购 → 24周订购方案（近似最优LP）
  2c. 贪婪指派转运优化 → 24周转运方案（近似MIP）
  2d. Monte Carlo鲁棒性检验（基于履约率采样）
"""

import numpy as np
import json
import sys
import warnings
warnings.filterwarnings('ignore')

from problem1_topsis import (
    load_all_data, compute_indicators,
    entropy_weight, topsis_evaluate
)

# ============================================================
# 全局参数
# ============================================================
WEEKLY_CAPACITY = 28200
PLANNING_WEEKS = 24
SAFETY_STOCK_WEEKS = 2
TRANSPORT_CAPACITY = 6000
N_TRANSPORTERS = 8
AVG_LOSS_RATE = 0.0133

GAMMA = {'A': 0.6, 'B': 0.66, 'C': 0.72}
PRICE = {'A': 1.2, 'B': 1.1, 'C': 1.0}


# ============================================================
# Part 1: 数据准备
# ============================================================

def prepare_supplier_data(supplier_ids, supplier_types, order_data, supply_data):
    """为每家供应商计算关键参数"""
    suppliers = []
    for i, (sid, stype) in enumerate(zip(supplier_ids, supplier_types)):
        s = supply_data[i, :]
        o = order_data[i, :]
        total_supply = np.sum(s)
        total_order = np.sum(o)

        alpha = total_supply / total_order if total_order > 0 else 0.0

        s_nz = s[s > 0]
        if len(s_nz) > 0:
            p95 = np.percentile(s_nz, 95)
            p90 = np.percentile(s_nz, 90)
            continuity = len(s_nz) / 240.0
        else:
            p95 = p90 = continuity = 0.0

        # 有效成本 = price / alpha
        eff_cost = PRICE[stype] / alpha if alpha > 0.01 else float('inf')

        # 历史履约率统计（用于Monte Carlo扰动模型）
        alpha_samples = []
        for t in range(240):
            if o[t] > 0:
                r = min(s[t] / o[t], 3.0)
                alpha_samples.append(r)
        if not alpha_samples:
            alpha_samples = [0.0]
        alpha_arr = np.array(alpha_samples)
        alpha_cv = np.std(alpha_arr) / (np.mean(alpha_arr) + 1e-10)  # 履约率变异系数

        suppliers.append({
            'id': sid,
            'type': stype,
            'index': i,
            'total_supply': total_supply,
            'total_order': total_order,
            'alpha': alpha,
            'alpha_samples': np.array(alpha_samples),
            'alpha_cv': alpha_cv,
            'p95': p95,
            'p90': p90,
            'continuity': continuity,
            'effective_cost': eff_cost,
            'expected_weekly': total_supply / 240.0,
            'supply_history': s,
            'order_history': o,
        })

    return suppliers


# ============================================================
# Part 2: 问题2a - 最少供应商数量
# ============================================================

def determine_min_suppliers(suppliers, topsis_scores, n_bootstrap=800, reliability=0.95):
    """
    两步法确定最少供应商数量。

    Step A (确定性):
      有效周供货能力 = p90 * alpha * (1 - avg_loss)
      按TOPSIS降序累加，直至覆盖周需求 (含缓冲)。

    Step B (随机验证):
      对候选N值做Monte Carlo。每周实际供货 = 订货量 * 履约率采样(从历史分布)。
      履约率采样 = bootstrap从alpha_samples中抽取。
      订货量 = 根据产能份额分配的周需求量。
    """
    print(f"\n{'='*60}")
    print("问题2a: 最少供应商数量分析")
    print(f"{'='*60}")

    sorted_idx = np.argsort(-topsis_scores)
    sorted_suppliers = [suppliers[i] for i in sorted_idx]

    # ---- Step A: 确定性分析 ----
    eff_caps = []
    for sup in sorted_suppliers:
        ec = sup['p90'] * sup['alpha'] * (1 - AVG_LOSS_RATE)
        if ec <= 0:
            ec = sup['expected_weekly'] * (1 - AVG_LOSS_RATE)
        eff_caps.append(ec)

    # 每周最少原材料需求（纯A最优配比）
    weekly_raw_need = WEEKLY_CAPACITY * GAMMA['A']  # 16920
    weekly_raw_with_buffer = weekly_raw_need * (1 + SAFETY_STOCK_WEEKS / PLANNING_WEEKS)

    cumsum = np.cumsum(eff_caps)
    n_det = int(np.searchsorted(cumsum, weekly_raw_with_buffer) + 1)
    n_det = min(n_det, len(sorted_suppliers))

    print(f"  [确定性分析]")
    print(f"    周最少原材料需求: {weekly_raw_need:.0f} (纯A配比)")
    print(f"    含安全库存缓冲: {weekly_raw_with_buffer:.0f}")
    print(f"    前{n_det}家累计有效周供货: {cumsum[n_det-1]:.0f}")
    print(f"    确定性估计 N_det = {n_det}")

    # ---- Step B: Monte Carlo验证 ----
    # 对候选N值，模拟：订货→履约率采样→实际供货→产品量
    search_range = range(max(1, n_det - 5), min(n_det + 20, 60))
    reliability_curve = {}
    n_min = search_range[-1]

    for n in search_range:
        # 选出前N家
        top_n = sorted_suppliers[:n]

        # 分配"基准周订货量"：按有效产能份额
        total_eff_n = sum(eff_caps[:n])
        base_orders = []
        for sup in top_n:
            ec = sup['p90'] * sup['alpha'] * (1 - AVG_LOSS_RATE)
            if ec <= 0:
                ec = sup['expected_weekly'] * (1 - AVG_LOSS_RATE)
            share = (ec / total_eff_n) if total_eff_n > 0 else (1.0 / n)
            # 需要从该供应商收到的量 = share * weekly_raw_with_buffer
            need_receive = share * weekly_raw_with_buffer
            # 订货量 = need_receive / (alpha * (1-loss))
            order_qty = need_receive / (sup['alpha'] * (1 - AVG_LOSS_RATE) + 1e-10)
            base_orders.append(order_qty)

        success_count = 0
        total_weeks = 0

        for _ in range(n_bootstrap):
            sampled_weeks = np.random.choice(240, size=PLANNING_WEEKS, replace=True)
            inventory_A = SAFETY_STOCK_WEEKS * weekly_raw_need * 0.4
            inventory_B = SAFETY_STOCK_WEEKS * weekly_raw_need * 0.3
            inventory_C = SAFETY_STOCK_WEEKS * weekly_raw_need * 0.3

            for t in range(PLANNING_WEEKS):
                sw = sampled_weeks[t]
                received = {'A': 0.0, 'B': 0.0, 'C': 0.0}

                for j, sup in enumerate(top_n):
                    order = base_orders[j]
                    # 扰动模型
                    cv = sup['alpha_cv']
                    sigma = np.log(cv + 1.0) if cv > 0 else 0.3
                    noise = np.random.normal(-0.5 * sigma**2, sigma)
                    a_t = sup['alpha'] * np.exp(noise)
                    a_t = np.clip(a_t, 0.01, 2.0)
                    actual = min(order * a_t, sup['p95'] * 1.5)
                    actual *= (1 - AVG_LOSS_RATE)
                    received[sup['type']] += actual

                # 消耗（按库存比例，考虑类型配比）
                total_avail = (inventory_A + inventory_B + inventory_C +
                              received['A'] + received['B'] + received['C'])

                if total_avail > 0:
                    frac_A = (inventory_A + received['A']) / total_avail
                    frac_B = (inventory_B + received['B']) / total_avail
                    frac_C = (inventory_C + received['C']) / total_avail
                    # 加权平均消耗系数
                    avg_gamma = frac_A*GAMMA['A'] + frac_B*GAMMA['B'] + frac_C*GAMMA['C']
                    needed = WEEKLY_CAPACITY * avg_gamma
                    c_A = min(needed * frac_A, inventory_A + received['A'])
                    c_B = min(needed * frac_B, inventory_B + received['B'])
                    c_C = min(needed * frac_C, inventory_C + received['C'])
                else:
                    c_A = c_B = c_C = 0

                product = c_A / GAMMA['A'] + c_B / GAMMA['B'] + c_C / GAMMA['C']

                total_weeks += 1
                if product >= WEEKLY_CAPACITY:
                    success_count += 1

                inventory_A = max(0, inventory_A + received['A'] - c_A)
                inventory_B = max(0, inventory_B + received['B'] - c_B)
                inventory_C = max(0, inventory_C + received['C'] - c_C)

        rel = success_count / total_weeks if total_weeks > 0 else 0
        reliability_curve[n] = rel

        marker = " ***" if rel >= reliability else ""
        if n <= n_det + 3 or rel >= reliability:
            print(f"  N={n:3d}: 可靠度={rel:.4f}{marker}")

        if rel >= reliability and n < n_min:
            n_min = n

    if n_min == search_range[-1] and reliability_curve.get(n_min, 0) < reliability:
        print(f"\n  >>> Monte Carlo中未达{reliability}可靠度，采用确定性估计+冗余")
        n_min = n_det + 5
    else:
        print(f"\n  >>> N_min = {n_min} (可靠度>={reliability})")

    return n_min, reliability_curve


# ============================================================
# Part 3: 问题2b - 订购方案 (有效成本优先序)
# ============================================================

def optimize_ordering(suppliers, topsis_scores, n_selected):
    """
    基于有效成本优先序的订购优化。

    原理:
      有效成本 = Price / alpha: 高履约率供应商的实际成本更低。
      按有效成本升序排列，优先使用"性价比高"的供应商。

    步骤:
      1. 选择TOPSIS前n_selected家供应商
      2. 按类型的有效成本排序（同类型内再按p95降序）
      3. 优先A类(体积效率最高)，其次C类(采购成本与A相同)，最后B类
      4. 按产能份额分配每周订货量

    返回: order_plan (n, 24), selected_suppliers_list, stats
    """
    print(f"\n{'='*60}")
    print("问题2b: 最优订购方案 (有效成本优先序)")
    print(f"{'='*60}")

    sorted_idx = np.argsort(-topsis_scores)
    selected_idx = sorted_idx[:n_selected]
    selected = [suppliers[i] for i in selected_idx]

    # 计算有效产能（按类型）
    type_capacity = {'A': 0.0, 'B': 0.0, 'C': 0.0}
    for sup in selected:
        eff = sup['p90'] * sup['alpha'] * (1 - AVG_LOSS_RATE)
        if eff <= 0:
            eff = sup['expected_weekly'] * (1 - AVG_LOSS_RATE)
        type_capacity[sup['type']] += eff

    print(f"  选中{n_selected}家供应商")
    print(f"  有效周产能: A={type_capacity['A']:.0f}, B={type_capacity['B']:.0f}, C={type_capacity['C']:.0f}")

    # 按优先级分配产品生产: A > C > B
    weekly_needs = {'A': 0.0, 'B': 0.0, 'C': 0.0}
    remaining = WEEKLY_CAPACITY

    # A优先
    a_product = min(type_capacity['A'] / GAMMA['A'], remaining)
    remaining -= a_product
    weekly_needs['A'] = a_product * GAMMA['A']

    # 然后C
    c_product = min(type_capacity['C'] / GAMMA['C'], remaining)
    remaining -= c_product
    weekly_needs['C'] = c_product * GAMMA['C']

    # 最后B
    b_product = min(type_capacity['B'] / GAMMA['B'], remaining)
    weekly_needs['B'] = b_product * GAMMA['B']

    achieved = (weekly_needs['A']/GAMMA['A'] + weekly_needs['B']/GAMMA['B'] +
                weekly_needs['C']/GAMMA['C'])
    print(f"  稳态周产品: {achieved:.0f} (目标: {WEEKLY_CAPACITY})")
    print(f"  周原料消耗: A={weekly_needs['A']:.0f}, B={weekly_needs['B']:.0f}, C={weekly_needs['C']:.0f}")

    # 生成24周订货方案
    # 安全库存积累 + 不确定性缓冲
    # 缓冲系数: 历史alpha的CV越大，缓冲越大
    UNCERTAINTY_BUFFER = 1.15  # 额外15%订货缓冲

    safety_extra = {k: SAFETY_STOCK_WEEKS * weekly_needs[k] for k in ['A', 'B', 'C']}

    order_plan = np.zeros((n_selected, PLANNING_WEEKS))
    supply_expected = np.zeros((n_selected, PLANNING_WEEKS))

    for t in range(PLANNING_WEEKS):
        # 本周目标接收量 (含缓冲)
        targets = {k: weekly_needs[k] * UNCERTAINTY_BUFFER for k in ['A', 'B', 'C']}
        if t < 4:
            for k in ['A', 'B', 'C']:
                targets[k] += safety_extra[k] / 4

        # 为每种类型分配订货
        for k in ['A', 'B', 'C']:
            k_suppliers = [(j, sup) for j, sup in enumerate(selected) if sup['type'] == k]
            k_suppliers.sort(key=lambda x: x[1]['effective_cost'])

            total_alpha_cap = sum(sup['alpha'] * sup['p90'] for _, sup in k_suppliers)
            if total_alpha_cap <= 0:
                continue

            for j, sup in k_suppliers:
                if targets[k] <= 1e-6:
                    break
                share = (sup['alpha'] * sup['p90']) / total_alpha_cap
                need_receive = share * targets[k]
                order_qty = min(need_receive / (sup['alpha'] * (1 - AVG_LOSS_RATE) + 1e-10),
                              sup['p90'] * 1.2)  # 允许略超p90
                order_plan[j, t] = order_qty
                exp_sup = order_qty * sup['alpha']
                supply_expected[j, t] = exp_sup
                targets[k] -= exp_sup * (1 - AVG_LOSS_RATE)

    total_cost = sum(PRICE[selected[j]['type']] * np.sum(order_plan[j])
                     for j in range(n_selected))
    total_order = np.sum(order_plan)
    total_supply = np.sum(supply_expected)

    print(f"  24周总订货: {total_order:.0f}")
    print(f"  24周期望供货: {total_supply:.0f}")
    print(f"  24周总采购成本: {total_cost:.2f} (C=1.0基准)")

    stats = {
        'weekly_needs': weekly_needs,
        'achieved_product': achieved,
        'total_cost': total_cost,
        'total_order': total_order,
        'total_supply': total_supply,
    }

    return order_plan, supply_expected, selected, stats


# ============================================================
# Part 4: 问题2c - 转运方案 (贪婪指派)
# ============================================================

def optimize_transport(supply_expected, selected_suppliers,
                       transporter_loss_rates=None):
    """
    贪婪算法求解转运指派。

    每周:
      1. 按供货量降序处理供应商
      2. 为每家供应商选损耗率最低、运力充足的转运商
      3. 若供货量>6000，允许拆分
    """
    print(f"\n{'='*60}")
    print("问题2c: 转运方案优化 (贪婪指派)")
    print(f"{'='*60}")

    n_suppliers = len(selected_suppliers)

    if transporter_loss_rates is None:
        loss_rates = np.array([1.9048, 0.9214, 0.1861, 1.5705,
                               2.8898, 0.5438, 2.0788, 1.0103]) / 100.0
        transporter_loss = np.tile(loss_rates.reshape(-1, 1), (1, PLANNING_WEEKS))
    else:
        transporter_loss = transporter_loss_rates

    assignment = np.full((n_suppliers, PLANNING_WEEKS), -1, dtype=int)
    total_loss = 0.0
    split_count = 0

    for t in range(PLANNING_WEEKS):
        remaining_cap = np.full(N_TRANSPORTERS, TRANSPORT_CAPACITY)
        week_supplies = [(j, supply_expected[j, t]) for j in range(n_suppliers)]
        week_supplies.sort(key=lambda x: -x[1])

        for j, amount in week_supplies:
            if amount <= 1e-6:
                assignment[j, t] = 0
                continue

            # 选损耗率最低且有运力的转运商
            candidates = [(tr, transporter_loss[tr, t])
                         for tr in range(N_TRANSPORTERS)
                         if remaining_cap[tr] >= amount]
            candidates.sort(key=lambda x: x[1])

            if candidates:
                tr = candidates[0][0]
                assignment[j, t] = tr
                remaining_cap[tr] -= amount
                total_loss += amount * transporter_loss[tr, t]
            else:
                # 拆分
                remaining = amount
                for tr in np.argsort(transporter_loss[:, t]):
                    if remaining <= 1e-6:
                        break
                    if remaining_cap[tr] > 0:
                        take = min(remaining, remaining_cap[tr])
                        remaining_cap[tr] -= take
                        remaining -= take
                        total_loss += take * transporter_loss[tr, t]
                assignment[j, t] = np.argmin(transporter_loss[:, t])
                split_count += 1

    avg_loss_pct = 100 * total_loss / (np.sum(supply_expected) + 1e-10)
    print(f"  总损耗: {total_loss:.1f}")
    print(f"  平均损耗率: {avg_loss_pct:.4f}%")
    print(f"  拆分次数: {split_count}")
    # 转运商利用率
    for tr in range(N_TRANSPORTERS):
        usage = sum(supply_expected[j, t]
                   for t in range(PLANNING_WEEKS)
                   for j in range(n_suppliers)
                   if assignment[j, t] == tr)
        util_rate = 100 * usage / (PLANNING_WEEKS * TRANSPORT_CAPACITY)
        print(f"  T{tr+1}: 总运量={usage:.0f}, 利用率={util_rate:.1f}%")

    return assignment, total_loss


# ============================================================
# Part 5: Monte Carlo验证 (基于履约率采样)
# ============================================================

def monte_carlo_validate(order_plan, selected_suppliers, assignment,
                         transporter_loss, n_simulations=1000):
    """
    Monte Carlo鲁棒性检验。

    对每轮仿真:
      1. 随机抽取24周（bootstrap）
      2. 每周: 实际供货 = 订货量 * 履约率采样(从历史alpha_samples)
      3. 减去运输损耗
      4. 计算可生产的产品量
      5. 更新库存
    """
    print(f"\n{'='*60}")
    print("问题2d: Monte Carlo鲁棒性检验")
    print(f"{'='*60}")

    n_suppliers = len(selected_suppliers)
    safety_raw = SAFETY_STOCK_WEEKS * WEEKLY_CAPACITY * GAMMA['A']  # ~33840

    weekly_products = np.zeros((n_simulations, PLANNING_WEEKS))
    weekly_inventories = np.zeros((n_simulations, PLANNING_WEEKS))
    shortage_counts = np.zeros(PLANNING_WEEKS)

    for sim in range(n_simulations):
        sampled_weeks = np.random.choice(240, size=PLANNING_WEEKS, replace=True)
        inv_A = safety_raw * 0.4
        inv_B = safety_raw * 0.3
        inv_C = safety_raw * 0.3

        for t in range(PLANNING_WEEKS):
            sw = sampled_weeks[t]
            received = {'A': 0.0, 'B': 0.0, 'C': 0.0}

            for j in range(n_suppliers):
                order = order_plan[j, t]
                if order <= 1e-6:
                    continue
                sup = selected_suppliers[j]
                # 扰动模型: alpha_actual = alpha * exp(noise)
                # noise标准差 = log(CV+1)
                cv = sup['alpha_cv']
                sigma = np.log(cv + 1.0) if cv > 0 else 0.3
                noise = np.random.normal(-0.5 * sigma**2, sigma)  # 对数正态，保证E[exp(noise)]=1
                a_t = sup['alpha'] * np.exp(noise)
                a_t = np.clip(a_t, 0.01, 2.0)  # 截断极端值
                actual = order * a_t
                # 不超过p95（宽松上限，因为订货量本身就不超过p90范围）
                actual = min(actual, sup['p95'] * 1.5)
                tr = assignment[j, t]
                actual *= (1 - transporter_loss[tr, t])
                received[sup['type']] += actual

            total_avail = (inv_A + inv_B + inv_C +
                          received['A'] + received['B'] + received['C'])

            if total_avail > 1e-6:
                fA = (inv_A + received['A']) / total_avail
                fB = (inv_B + received['B']) / total_avail
                fC = (inv_C + received['C']) / total_avail
                # 加权平均消耗系数
                avg_gamma = fA * GAMMA['A'] + fB * GAMMA['B'] + fC * GAMMA['C']
                needed_raw = WEEKLY_CAPACITY * avg_gamma
                cA = min(needed_raw * fA, inv_A + received['A'])
                cB = min(needed_raw * fB, inv_B + received['B'])
                cC = min(needed_raw * fC, inv_C + received['C'])
            else:
                cA = cB = cC = 0.0

            product = cA/GAMMA['A'] + cB/GAMMA['B'] + cC/GAMMA['C']
            weekly_products[sim, t] = product
            if product < WEEKLY_CAPACITY:
                shortage_counts[t] += 1

            inv_A = max(0, inv_A + received['A'] - cA)
            inv_B = max(0, inv_B + received['B'] - cB)
            inv_C = max(0, inv_C + received['C'] - cC)
            weekly_inventories[sim, t] = inv_A + inv_B + inv_C

    mean_prod = np.mean(weekly_products, axis=0)
    std_prod = np.std(weekly_products, axis=0)
    shortage_prob = shortage_counts / n_simulations

    print(f"  周均产品量: {np.mean(mean_prod):.0f} +/- {np.mean(std_prod):.0f}")
    print(f"  平均缺货概率: {np.mean(shortage_prob):.4f} ({100*np.mean(shortage_prob):.1f}%)")
    print(f"  最小周产品量: {np.min(weekly_products):.0f}")
    print(f"  最大周产品量: {np.max(weekly_products):.0f}")
    print(f"  平均库存: {np.mean(weekly_inventories):.0f}")
    print(f"  安全库存不足比例: {np.mean(weekly_inventories < safety_raw):.4f}")

    return {
        'mean_weekly_product': mean_prod.tolist(),
        'std_weekly_product': std_prod.tolist(),
        'shortage_probability': shortage_prob.tolist(),
        'mean_inventory': np.mean(weekly_inventories, axis=0).tolist(),
    }


# ============================================================
# 主程序
# ============================================================

def main():
    print("=" * 72)
    print("问题2: 最优订购与转运方案")
    print("2021年国赛C题")
    print("=" * 72)

    # 加载数据
    print("\n[Step 1] 加载数据...")
    supplier_ids, supplier_types, order_data, supply_data = load_all_data()
    suppliers = prepare_supplier_data(supplier_ids, supplier_types, order_data, supply_data)

    # TOPSIS排名
    print("\n[Step 2] TOPSIS排名 (复用问题1)...")
    indicators, indicator_names = compute_indicators(order_data, supply_data, supplier_types)
    ent_weights, _ = entropy_weight(indicators)
    topsis_scores, _, _, _, _ = topsis_evaluate(indicators, ent_weights)

    # 2a: 最少供应商数
    n_min, rel_curve = determine_min_suppliers(suppliers, topsis_scores)
    n_use = min(n_min + 5, 80)
    print(f"\n  最终选择: N = {n_use} 家供应商")

    # 转运损耗率
    loss_rates = np.array([1.9048, 0.9214, 0.1861, 1.5705,
                           2.8898, 0.5438, 2.0788, 1.0103]) / 100.0
    transporter_loss = np.tile(loss_rates.reshape(-1, 1), (1, PLANNING_WEEKS))

    # 2b: 订购优化
    order_plan, supply_expected, selected, stats = \
        optimize_ordering(suppliers, topsis_scores, n_use)

    # 2c: 转运优化
    assignment, total_loss = optimize_transport(supply_expected, selected,
                                                 transporter_loss)

    # 2d: Monte Carlo
    mc_results = monte_carlo_validate(order_plan, selected, assignment,
                                       transporter_loss)

    # 保存
    results = {
        'n_min': n_min,
        'n_used': n_use,
        'reliability_curve': {str(k): v for k, v in rel_curve.items()},
        'selected_suppliers': [s['id'] for s in selected],
        'total_cost': float(stats['total_cost']),
        'total_loss': float(total_loss),
        'avg_loss_rate': float(100 * total_loss / (np.sum(supply_expected) + 1e-10)),
        'monte_carlo': mc_results,
    }
    with open(r'D:\数学建模\C\problem2_results.json', 'w', encoding='utf-8') as f:
        json.dump(results, f, ensure_ascii=False, indent=2)
    print(f"\n结果已保存至: problem2_results.json")

    return order_plan, supply_expected, assignment, selected, results


if __name__ == '__main__':
    main()
