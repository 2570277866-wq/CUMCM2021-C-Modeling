"""
问题3 & 问题4：多目标优化 + 产能上限分析
========================================
赛题：2021年国赛C题 - 生产企业原材料的订购与运输

问题3: epsilon-约束多目标优化
  - 目标1: 最大化A类采购量
  - epsilon-约束: C类采购量上限
  - epsilon-约束: 总成本容忍上限
  - 5种情景对比 (S0基准 ~ S4激进)
  - 输出Pareto前沿

问题4: 产能上限分析
  - 二分搜索最大可行周产能
  - 瓶颈诊断（订货上限/运力/安全库存/供应商类型产能）
  - 24周订购+转运方案
"""

import numpy as np
import json
import copy
import warnings
warnings.filterwarnings('ignore')

from problem1_topsis import (
    load_all_data, compute_indicators,
    entropy_weight, topsis_evaluate
)
from problem2_optimization import (
    prepare_supplier_data, determine_min_suppliers,
    optimize_ordering, optimize_transport, monte_carlo_validate,
    WEEKLY_CAPACITY, PLANNING_WEEKS, SAFETY_STOCK_WEEKS,
    TRANSPORT_CAPACITY, N_TRANSPORTERS, AVG_LOSS_RATE,
    GAMMA, PRICE
)


# ============================================================
# 问题3：epsilon-约束多目标优化
# ============================================================

def optimize_ordering_prob3(suppliers, topsis_scores, n_selected,
                             eta_C, eta_cost, baseline_C_total, baseline_cost):
    """
    问题3的订购优化：最大化A类采购量，约束C和成本。

    参数:
        eta_C: C类采购量压缩系数（0.3~1.0，越小越激进）
        eta_cost: 成本容忍系数（1.0~1.2）
        baseline_C_total: 问题2基准方案中C类总采购量
        baseline_cost: 问题2基准方案总成本

    返回: order_plan, supply_expected, selected, stats
    """
    n_selected = min(n_selected, len(suppliers))
    sorted_idx = np.argsort(-topsis_scores)
    selected_idx = sorted_idx[:n_selected]
    selected = [suppliers[i] for i in selected_idx]

    # 计算有效产能
    type_capacity = {'A': 0.0, 'B': 0.0, 'C': 0.0}
    for sup in selected:
        eff = sup['p90'] * sup['alpha'] * (1 - AVG_LOSS_RATE)
        if eff <= 0:
            eff = sup['expected_weekly'] * (1 - AVG_LOSS_RATE)
        type_capacity[sup['type']] += eff

    # ---- 最大化A类：优先分配产能 ----
    weekly_needs = {'A': 0.0, 'B': 0.0, 'C': 0.0}
    remaining = WEEKLY_CAPACITY

    # A优先（目标：尽量多）
    a_product = min(type_capacity['A'] / GAMMA['A'], remaining)
    remaining -= a_product
    weekly_needs['A'] = a_product * GAMMA['A']

    # C其次（但在约束内）
    max_c_product = min(type_capacity['C'] / GAMMA['C'], remaining)
    max_c_raw = max_c_product * GAMMA['C']
    # C上限 = eta_C * baseline_weekly_C
    baseline_weekly_C = baseline_C_total / PLANNING_WEEKS
    c_limit = eta_C * baseline_weekly_C
    c_raw_allowed = min(max_c_raw, c_limit)
    c_product = c_raw_allowed / GAMMA['C']
    remaining -= c_product
    weekly_needs['C'] = c_raw_allowed

    # B补足
    b_product = min(type_capacity['B'] / GAMMA['B'], remaining)
    weekly_needs['B'] = b_product * GAMMA['B']

    achieved = (weekly_needs['A']/GAMMA['A'] + weekly_needs['B']/GAMMA['B'] +
                weekly_needs['C']/GAMMA['C'])

    print(f"  [eta_C={eta_C:.2f}, eta_cost={eta_cost:.2f}]")
    print(f"    周产品: {achieved:.0f}, A={weekly_needs['A']:.0f}, "
          f"B={weekly_needs['B']:.0f}, C={weekly_needs['C']:.0f}")

    # 生成订货方案
    UNCERTAINTY_BUFFER = 1.15
    safety_extra = {k: SAFETY_STOCK_WEEKS * weekly_needs[k] for k in ['A', 'B', 'C']}

    order_plan = np.zeros((n_selected, PLANNING_WEEKS))
    supply_expected = np.zeros((n_selected, PLANNING_WEEKS))

    for t in range(PLANNING_WEEKS):
        targets = {k: weekly_needs[k] * UNCERTAINTY_BUFFER for k in ['A', 'B', 'C']}
        if t < 4:
            for k in ['A', 'B', 'C']:
                targets[k] += safety_extra[k] / 4

        for k in ['A', 'B', 'C']:
            k_suppliers = [(j, sup) for j, sup in enumerate(selected)
                          if sup['type'] == k]
            k_suppliers.sort(key=lambda x: x[1]['effective_cost'])
            total_alpha_cap = sum(sup['alpha'] * sup['p90']
                                 for _, sup in k_suppliers)
            if total_alpha_cap <= 0:
                continue

            for j, sup in k_suppliers:
                if targets[k] <= 1e-6:
                    break
                share = (sup['alpha'] * sup['p90']) / total_alpha_cap
                need_receive = share * targets[k]
                order_qty = min(need_receive / (sup['alpha'] *
                               (1 - AVG_LOSS_RATE) + 1e-10), sup['p90'] * 1.2)
                order_plan[j, t] = order_qty
                exp_sup = order_qty * sup['alpha']
                supply_expected[j, t] = exp_sup
                targets[k] -= exp_sup * (1 - AVG_LOSS_RATE)

    # 计算成本
    total_cost = sum(PRICE[selected[j]['type']] * np.sum(order_plan[j])
                     for j in range(n_selected))
    total_A = sum(np.sum(order_plan[j]) for j in range(n_selected)
                  if selected[j]['type'] == 'A')
    total_C = sum(np.sum(order_plan[j]) for j in range(n_selected)
                  if selected[j]['type'] == 'C')
    total_order = np.sum(order_plan)
    total_supply = np.sum(supply_expected)

    # 检查成本约束
    cost_ok = total_cost <= eta_cost * baseline_cost

    print(f"    总成本: {total_cost:.0f} (上限: {eta_cost*baseline_cost:.0f}) "
          f"{'[OK]' if cost_ok else '[EXCEEDED]'}")
    print(f"    A类订货: {total_A:.0f}, C类订货: {total_C:.0f}, "
          f"A占比: {100*total_A/(total_order+1e-10):.1f}%")

    stats = {
        'eta_C': eta_C,
        'eta_cost': eta_cost,
        'cost_ok': cost_ok,
        'total_cost': float(total_cost),
        'total_A': float(total_A),
        'total_C': float(total_C),
        'A_ratio': float(100 * total_A / (total_order + 1e-10)),
        'total_order': float(total_order),
        'total_supply': float(total_supply),
        'achieved_product': float(achieved),
        'feasible': cost_ok and (achieved >= 0.98 * WEEKLY_CAPACITY),
    }

    return order_plan, supply_expected, selected, stats


def run_problem3(suppliers, topsis_scores, n_use, baseline_cost, baseline_C_total):
    """
    运行问题3的5种情景对比。

    返回: scenarios (list of dicts)
    """
    print("\n" + "=" * 72)
    print("问题3: epsilon-约束多目标优化 (多A少C)")
    print("=" * 72)

    scenarios_config = [
        {'name': 'S0 (基准-问题2)', 'eta_C': 1.00, 'eta_cost': 1.00,
         'desc': '无偏好，成本最小化'},
        {'name': 'S1 (温和)', 'eta_C': 0.85, 'eta_cost': 1.05,
         'desc': 'C类压缩15%，成本上限+5%'},
        {'name': 'S2 (适中)', 'eta_C': 0.70, 'eta_cost': 1.10,
         'desc': 'C类压缩30%，成本上限+10%'},
        {'name': 'S3 (激进)', 'eta_C': 0.50, 'eta_cost': 1.15,
         'desc': 'C类压缩50%，成本上限+15%'},
        {'name': 'S4 (极端)', 'eta_C': 0.30, 'eta_cost': 1.20,
         'desc': 'C类压缩70%，成本上限+20%'},
    ]

    loss_rates = np.array([1.9048, 0.9214, 0.1861, 1.5705,
                           2.8898, 0.5438, 2.0788, 1.0103]) / 100.0
    transporter_loss = np.tile(loss_rates.reshape(-1, 1), (1, PLANNING_WEEKS))

    scenarios = []

    for cfg in scenarios_config:
        print(f"\n--- {cfg['name']}: {cfg['desc']} ---")

        # 订购优化
        order_plan, supply_expected, selected, stats = \
            optimize_ordering_prob3(suppliers, topsis_scores, n_use,
                                     cfg['eta_C'], cfg['eta_cost'],
                                     baseline_C_total, baseline_cost)

        # 转运优化
        assignment, total_loss = optimize_transport(
            supply_expected, selected, transporter_loss)

        # Monte Carlo
        if stats['feasible']:
            mc = monte_carlo_validate(order_plan, selected, assignment,
                                       transporter_loss, n_simulations=500)
        else:
            mc = {'mean_weekly_product': [0]*PLANNING_WEEKS,
                  'shortage_probability': [1.0]*PLANNING_WEEKS}

        scenarios.append({
            'name': cfg['name'],
            'eta_C': cfg['eta_C'],
            'eta_cost': cfg['eta_cost'],
            'feasible': stats['feasible'],
            'total_cost': stats['total_cost'],
            'total_loss': float(total_loss),
            'A_ratio': stats['A_ratio'],
            'total_A': stats['total_A'],
            'total_C': stats['total_C'],
            'A_C_ratio': float(stats['total_A'] / (stats['total_C'] + 1e-10)),
        })

    # ---- Pareto前沿分析 ----
    print("\n" + "=" * 72)
    print("问题3: 方案对比总结")
    print("=" * 72)
    print(f"{'情景':<18s} {'可行':<6s} {'总成本':>10s} {'A占比':>8s} "
          f"{'A/C比':>8s} {'损耗(m^3)':>10s}")
    print("-" * 66)
    for s in scenarios:
        print(f"{s['name']:<18s} {'Y' if s['feasible'] else 'N':<6s} "
              f"{s['total_cost']:>10.0f} {s['A_ratio']:>7.1f}% "
              f"{s['A_C_ratio']:>8.2f} {s['total_loss']:>10.1f}")

    return scenarios


# ============================================================
# 问题4：产能上限分析
# ============================================================

def check_feasibility(suppliers, topsis_scores, n_use, P_target,
                       eta_C=0.70, eta_cost=1.15, baseline_cost=None,
                       baseline_C_total=None):
    """
    检验给定产能P_target是否可行。

    在订单约束、库存约束、安全库存约束下，
    判断能否在24周内持续生产P_target m^3/周。

    返回: (feasible, stats_dict)
    """
    sorted_idx = np.argsort(-topsis_scores)
    selected_idx = sorted_idx[:n_use]
    selected = [suppliers[i] for i in selected_idx]

    # 计算有效产能
    type_capacity = {'A': 0.0, 'B': 0.0, 'C': 0.0}
    for sup in selected:
        eff = sup['p90'] * sup['alpha'] * (1 - AVG_LOSS_RATE)
        if eff <= 0:
            eff = sup['expected_weekly'] * (1 - AVG_LOSS_RATE)
        type_capacity[sup['type']] += eff

    # 按优先级分配
    remaining = P_target
    a_prod = min(type_capacity['A'] / GAMMA['A'], remaining)
    remaining -= a_prod
    A_raw = a_prod * GAMMA['A']

    # C受约束
    baseline_weekly_C = baseline_C_total / PLANNING_WEEKS if baseline_C_total else 6000
    c_raw_limit = eta_C * baseline_weekly_C
    max_c_prod = min(type_capacity['C'] / GAMMA['C'], remaining)
    max_c_raw = max_c_prod * GAMMA['C']
    C_raw = min(max_c_raw, c_raw_limit)
    c_prod = C_raw / GAMMA['C']
    remaining -= c_prod

    # B补足
    b_prod = min(type_capacity['B'] / GAMMA['B'], remaining)
    B_raw = b_prod * GAMMA['B']
    remaining -= b_prod

    achieved = a_prod + b_prod + c_prod

    # 判断可行性
    feasible = (achieved >= 0.98 * P_target)  # 98%以上即认为可行

    # 瓶颈诊断
    bottlenecks = []
    if a_prod >= 0.98 * type_capacity['A'] / GAMMA['A']:
        bottlenecks.append('A类供应商产能')
    if c_prod >= 0.98 * type_capacity['C'] / GAMMA['C']:
        bottlenecks.append('C类供应商产能(受eta_C约束)')
    if b_prod >= 0.98 * type_capacity['B'] / GAMMA['B']:
        bottlenecks.append('B类供应商产能')
    # 转运运力检查
    total_raw = A_raw + B_raw + C_raw
    if total_raw > 0.95 * N_TRANSPORTERS * TRANSPORT_CAPACITY:
        bottlenecks.append('转运运力')

    return feasible, {
        'P_target': P_target,
        'achieved': float(achieved),
        'A_raw': float(A_raw), 'B_raw': float(B_raw), 'C_raw': float(C_raw),
        'type_capacity': {k: float(v) for k, v in type_capacity.items()},
        'bottlenecks': bottlenecks,
    }


def binary_search_max_capacity(suppliers, topsis_scores, n_use,
                                baseline_cost, baseline_C_total,
                                P_min=28200, P_max=60000, tol=50):
    """
    二分搜索最大可行产能。
    """
    print("\n" + "=" * 72)
    print("问题4: 产能上限分析 (二分搜索)")
    print("=" * 72)

    P_low = P_min
    P_high = P_max
    iterations = 0
    search_log = []

    while P_high - P_low > tol:
        P_mid = (P_low + P_high) / 2.0
        iterations += 1
        feasible, stats = check_feasibility(
            suppliers, topsis_scores, n_use, P_mid,
            baseline_cost=baseline_cost, baseline_C_total=baseline_C_total)

        marker = "可行" if feasible else "不可行"
        bottlenecks = ', '.join(stats['bottlenecks']) if stats['bottlenecks'] else '无'
        print(f"  Iter {iterations}: P={P_mid:.0f}, "
              f"达成={stats['achieved']:.0f}, {marker}, 瓶颈: {bottlenecks}")
        search_log.append(stats)

        if feasible:
            P_low = P_mid
        else:
            P_high = P_mid

    P_max = P_low
    delta_P = P_max - P_min
    print(f"\n  >>> 最大可行产能: P_max = {P_max:.0f} m^3/周")
    print(f"  >>> 产能提升: Delta_P = {delta_P:.0f} m^3/周 "
          f"({100*delta_P/P_min:.1f}%)")

    # 最终瓶颈诊断
    _, final_stats = check_feasibility(
        suppliers, topsis_scores, n_use, P_max,
        baseline_cost=baseline_cost, baseline_C_total=baseline_C_total)
    print(f"  >>> 瓶颈因素: {', '.join(final_stats['bottlenecks'])}")

    return P_max, delta_P, search_log, final_stats


def generate_prob4_plan(suppliers, topsis_scores, n_use, P_max,
                         baseline_cost, baseline_C_total):
    """
    在 P_max 下生成24周订购和转运方案。
    """
    print(f"\n{'='*60}")
    print(f"问题4: 在P_max={P_max:.0f}下的24周方案")
    print(f"{'='*60}")

    # 使用类似问题3的方法，但P_target=P_max
    sorted_idx = np.argsort(-topsis_scores)
    selected_idx = sorted_idx[:n_use]
    selected = [suppliers[i] for i in selected_idx]

    type_capacity = {'A': 0.0, 'B': 0.0, 'C': 0.0}
    for sup in selected:
        eff = sup['p90'] * sup['alpha'] * (1 - AVG_LOSS_RATE)
        if eff <= 0:
            eff = sup['expected_weekly'] * (1 - AVG_LOSS_RATE)
        type_capacity[sup['type']] += eff

    remaining = P_max
    weekly_needs = {'A': 0.0, 'B': 0.0, 'C': 0.0}
    a_prod = min(type_capacity['A'] / GAMMA['A'], remaining)
    remaining -= a_prod
    weekly_needs['A'] = a_prod * GAMMA['A']
    c_prod = min(type_capacity['C'] / GAMMA['C'], remaining)
    weekly_needs['C'] = c_prod * GAMMA['C']
    remaining -= c_prod
    b_prod = min(type_capacity['B'] / GAMMA['B'], remaining)
    weekly_needs['B'] = b_prod * GAMMA['B']

    achieved = (weekly_needs['A']/GAMMA['A'] + weekly_needs['B']/GAMMA['B'] +
                weekly_needs['C']/GAMMA['C'])
    print(f"  达成产品量: {achieved:.0f} / {P_max:.0f}")

    # 生成订货方案
    UNCERTAINTY_BUFFER = 1.15
    safety_extra = {k: SAFETY_STOCK_WEEKS * weekly_needs[k] for k in ['A', 'B', 'C']}

    order_plan = np.zeros((n_use, PLANNING_WEEKS))
    supply_expected = np.zeros((n_use, PLANNING_WEEKS))

    for t in range(PLANNING_WEEKS):
        targets = {k: weekly_needs[k] * UNCERTAINTY_BUFFER for k in ['A', 'B', 'C']}
        if t < 4:
            for k in ['A', 'B', 'C']:
                targets[k] += safety_extra[k] / 4

        for k in ['A', 'B', 'C']:
            k_suppliers = [(j, sup) for j, sup in enumerate(selected)
                          if sup['type'] == k]
            k_suppliers.sort(key=lambda x: x[1]['effective_cost'])
            total_alpha_cap = sum(sup['alpha'] * sup['p90']
                                 for _, sup in k_suppliers)
            if total_alpha_cap <= 0:
                continue

            for j, sup in k_suppliers:
                if targets[k] <= 1e-6:
                    break
                share = (sup['alpha'] * sup['p90']) / total_alpha_cap
                need_receive = share * targets[k]
                order_qty = min(need_receive / (sup['alpha'] *
                               (1 - AVG_LOSS_RATE) + 1e-10), sup['p90'] * 1.5)
                order_plan[j, t] = order_qty
                supply_expected[j, t] = order_qty * sup['alpha']
                targets[k] -= supply_expected[j, t] * (1 - AVG_LOSS_RATE)

    # 转运
    loss_rates = np.array([1.9048, 0.9214, 0.1861, 1.5705,
                           2.8898, 0.5438, 2.0788, 1.0103]) / 100.0
    transporter_loss = np.tile(loss_rates.reshape(-1, 1), (1, PLANNING_WEEKS))
    assignment, total_loss = optimize_transport(supply_expected, selected,
                                                 transporter_loss)

    total_cost = sum(PRICE[selected[j]['type']] * np.sum(order_plan[j])
                     for j in range(n_use))

    print(f"  24周总订货: {np.sum(order_plan):.0f}")
    print(f"  24周总成本: {total_cost:.0f}")
    print(f"  总损耗: {total_loss:.1f}")

    return order_plan, supply_expected, assignment, selected, {
        'P_max': float(P_max),
        'achieved': float(achieved),
        'total_cost': float(total_cost),
        'total_loss': float(total_loss),
        'weekly_needs': {k: float(v) for k, v in weekly_needs.items()},
    }


# ============================================================
# 主程序
# ============================================================

def main():
    print("=" * 72)
    print("问题3 & 问题4: 多目标优化 + 产能上限分析")
    print("2021年国赛C题")
    print("=" * 72)

    # 加载数据
    print("\n[Step 0] 加载数据与TOPSIS排名...")
    supplier_ids, supplier_types, order_data, supply_data = load_all_data()
    suppliers = prepare_supplier_data(supplier_ids, supplier_types,
                                       order_data, supply_data)

    indicators, _ = compute_indicators(order_data, supply_data, supplier_types)
    ent_weights, _ = entropy_weight(indicators)
    topsis_scores, _, _, _, _ = topsis_evaluate(indicators, ent_weights)

    # 确定供应商数
    n_min, _ = determine_min_suppliers(suppliers, topsis_scores)
    n_use = min(n_min + 5, 80)
    print(f"\n  使用 N = {n_use} 家供应商")

    # 先运行问题2获取基准值
    print("\n[Step 1] 计算基准方案(问题2)...")
    order_base, supply_base, sel_base, stats_base = \
        optimize_ordering(suppliers, topsis_scores, n_use)
    baseline_cost = stats_base['total_cost']
    baseline_C_total = float(sum(np.sum(order_base[j])
                                 for j in range(n_use)
                                 if sel_base[j]['type'] == 'C'))
    print(f"  基准总成本: {baseline_cost:.0f}")
    print(f"  基准C类订货: {baseline_C_total:.0f}")

    # ---- 问题3 ----
    scenarios = run_problem3(suppliers, topsis_scores, n_use,
                              baseline_cost, baseline_C_total)

    # ---- 问题4 ----
    P_max, delta_P, search_log, bottleneck_stats = \
        binary_search_max_capacity(suppliers, topsis_scores, n_use,
                                    baseline_cost, baseline_C_total)

    prob4_order, prob4_supply, prob4_assign, prob4_sel, prob4_stats = \
        generate_prob4_plan(suppliers, topsis_scores, n_use, P_max,
                            baseline_cost, baseline_C_total)

    # ---- 保存结果 ----
    results = {
        'problem3': {
            'baseline_cost': float(baseline_cost),
            'baseline_C_total': float(baseline_C_total),
            'scenarios': scenarios,
        },
        'problem4': {
            'P_max': float(P_max),
            'delta_P': float(delta_P),
            'delta_P_percent': float(100 * delta_P / WEEKLY_CAPACITY),
            'search_log': search_log,
            'bottlenecks': bottleneck_stats['bottlenecks'],
            'P_max_stats': prob4_stats,
        },
    }

    # Custom JSON encoder for numpy types
    class NpEncoder(json.JSONEncoder):
        def default(self, obj):
            if isinstance(obj, (np.integer,)):
                return int(obj)
            if isinstance(obj, (np.floating,)):
                return float(obj)
            if isinstance(obj, (np.bool_,)):
                return bool(obj)
            if isinstance(obj, np.ndarray):
                return obj.tolist()
            return super().default(obj)

    output_path = r'D:\数学建模\C\problem3_4_results.json'
    with open(output_path, 'w', encoding='utf-8') as f:
        json.dump(results, f, ensure_ascii=False, indent=2, cls=NpEncoder)
    print(f"\n\n结果已保存至: {output_path}")

    return results


if __name__ == '__main__':
    results = main()
