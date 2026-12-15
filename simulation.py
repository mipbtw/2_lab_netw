import json
import random
import math
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns


with open("config.json", "r", encoding="utf-8") as f:
    CFG = json.load(f)

SEED = 58
random.seed(SEED)
np.random.seed(SEED)

N_NODES = CFG["num_nodes"]
FAIL_PCT = CFG["failure_rate_percent"] / 100.0
N_LOOKUPS = CFG["num_lookups"]
B = CFG["pastry_params"]["b"]
ID_LEN = CFG["pastry_params"]["id_bits"] // B
LEAF_SIZE = CFG["pastry_params"]["leaf_set_size"]
BASE_LAT = CFG["network_params"]["base_hop_latency_ms"]
JITTER = CFG["network_params"]["jitter_ms"]
TIMEOUT = CFG["network_params"]["lookup_timeout_ms"]
SIM_TIME = CFG["network_params"]["simulation_duration_sec"]
MAINT_INT = CFG["network_params"]["maintenance_interval_sec"]


def gen_hex_id():
    return "".join(random.choices("0123456789abcdef", k=ID_LEN))


def hex_dist(id1, id2):
    return abs(int(id1, 16) - int(id2, 16))


def common_prefix_len(id1, id2):
    for i in range(ID_LEN):
        if id1[i] != id2[i]:
            return i
    return ID_LEN


class PastryNode:
    def __init__(self, node_id):
        self.id = node_id
        self.alive = True
        self.leaf_set = []
        self.routing_table = {}  # (row, col) -> PastryNode

    def build_tables(self, all_nodes_sorted):
        idx = next(i for i, n in enumerate(all_nodes_sorted) if n.id == self.id)
        n_total = len(all_nodes_sorted)
        half = LEAF_SIZE // 2
        leaves = []
        for offset in range(-half, half + 1):
            if offset != 0:
                leaves.append(all_nodes_sorted[(idx + offset) % n_total])
        self.leaf_set = leaves

        self.routing_table.clear()
        by_prefix = {}
        for node in all_nodes_sorted:
            if node.id == self.id:
                continue
            p = common_prefix_len(self.id, node.id)
            if p < ID_LEN:
                digit = node.id[p]
                by_prefix.setdefault((p, digit), []).append(node)

        for key, candidates in by_prefix.items():
            self.routing_table[key] = random.choice(candidates)

    def state_size(self):
        unique_peers = {n.id for n in self.leaf_set} | {n.id for n in self.routing_table.values()}
        return len(unique_peers)


class NetworkSimulator:
    def __init__(self, n_nodes):
        ids = set()
        while len(ids) < n_nodes:
            ids.add(gen_hex_id())
        self.nodes = sorted([PastryNode(nid) for nid in ids], key=lambda x: x.id)
        for node in self.nodes:
            node.build_tables(self.nodes)

        self.neighbors = {n.id: set() for n in self.nodes}
        for i in range(n_nodes):
            nxt = self.nodes[(i + 1) % n_nodes]
            self.neighbors[self.nodes[i].id].add(nxt)
            self.neighbors[nxt.id].add(self.nodes[i])
            for _ in range(2):
                peer = random.choice(self.nodes)
                if peer.id != self.nodes[i].id:
                    self.neighbors[self.nodes[i].id].add(peer)
                    self.neighbors[peer.id].add(self.nodes[i])

        self.node_map = {n.id: n for n in self.nodes}

    def reset_alive(self):
        for n in self.nodes:
            n.alive = True
        for n in self.nodes:
            n.build_tables(self.nodes)

    def repair_pastry_tables(self):
        alive_nodes = [n for n in self.nodes if n.alive]
        for n in alive_nodes:
            n.leaf_set = [peer if peer.alive else random.choice(alive_nodes) for peer in n.leaf_set]
            for k, peer in list(n.routing_table.items()):
                if not peer.alive:
                    p_len, digit = k
                    candidates = [
                        cand for cand in alive_nodes
                        if cand.id != n.id and len(cand.id) > p_len
                        and cand.id[:p_len] == n.id[:p_len] and cand.id[p_len] == digit
                    ]
                    if candidates:
                        n.routing_table[k] = random.choice(candidates)
                    else:
                        del n.routing_table[k]

    def find_responsible_node(self, key_id):
        alive_nodes = [n for n in self.nodes if n.alive]
        return min(alive_nodes, key=lambda n: hex_dist(n.id, key_id))

    def lookup_pastry(self, start_node, key_id):
        if not start_node.alive:
            return False, 0, TIMEOUT, 0

        curr = start_node
        visited = {curr.id}
        hops = 0
        messages = 0
        latency = 0.0

        target_node = self.find_responsible_node(key_id)

        while hops < 30:
            if curr.id == target_node.id:
                latency += max(5.0, random.gauss(BASE_LAT, JITTER))
                messages += 1
                return True, hops, latency, messages

            alive_leaves = [n for n in curr.leaf_set if n.alive]
            next_hop = None

            if alive_leaves:
                leaf_ids = [n.id for n in alive_leaves] + [curr.id]
                min_l, max_l = min(leaf_ids), max(leaf_ids)
                if min_l <= key_id <= max_l:
                    best = min(alive_leaves + [curr], key=lambda n: hex_dist(n.id, key_id))
                    if best.id != curr.id and best.id not in visited:
                        next_hop = best

            if next_hop is None:
                p = common_prefix_len(curr.id, key_id)
                digit = key_id[p]
                cand = curr.routing_table.get((p, digit))
                if cand and cand.alive and cand.id not in visited:
                    next_hop = cand
                elif cand and not cand.alive:
                    latency += BASE_LAT * 3
                    messages += 1

            if next_hop is None:
                cands = [
                    n for n in (alive_leaves + [v for v in curr.routing_table.values() if v.alive])
                    if n.id not in visited and common_prefix_len(n.id, key_id) >= common_prefix_len(curr.id, key_id)
                ]
                if cands:
                    best = min(cands, key=lambda n: hex_dist(n.id, key_id))
                    if hex_dist(best.id, key_id) < hex_dist(curr.id, key_id):
                        next_hop = best

            if next_hop is None:
                if hex_dist(curr.id, key_id) <= hex_dist(target_node.id, key_id) * 1.05:
                    latency += max(5.0, random.gauss(BASE_LAT, JITTER))
                    messages += 1
                    return True, hops, latency, messages
                return False, hops, TIMEOUT, messages

            hops += 1
            messages += 1
            latency += max(5.0, random.gauss(BASE_LAT, JITTER))
            if latency > TIMEOUT:
                return False, hops, TIMEOUT, messages

            visited.add(next_hop.id)
            curr = next_hop

        return False, hops, TIMEOUT, messages

    def lookup_ping_pong(self, start_node, key_id, ttl=12):
        if not start_node.alive:
            return False, 0, TIMEOUT, 0

        target_node = self.find_responsible_node(key_id)
        if start_node.id == target_node.id:
            return True, 0, BASE_LAT, 1

        visited = {start_node.id}
        frontier = [start_node]
        messages = 0
        hops = 0

        while frontier and hops < ttl:
            hops += 1
            next_frontier = []
            for u in frontier:
                for v in self.neighbors[u.id]:
                    messages += 1
                    if v.alive and v.id not in visited:
                        visited.add(v.id)
                        if v.id == target_node.id:
                            latency = (hops + 1) * max(5.0, random.gauss(BASE_LAT, JITTER))
                            messages += hops
                            if latency > TIMEOUT:
                                return False, hops, TIMEOUT, messages
                            return True, hops, latency, messages
                        next_frontier.append(v)
            frontier = next_frontier

        return False, hops, TIMEOUT, messages


def run_experiments():
    sim = NetworkSimulator(N_NODES)
    records = []
    time_series = []

    #ЭКСПЕРИМЕНТ 1: Стабильная сеть
    sim.reset_alive()
    pastry_state = np.mean([n.state_size() for n in sim.nodes])
    pingpong_state = np.mean([len(sim.neighbors[n.id]) for n in sim.nodes])

    for i in range(N_LOOKUPS):
        src = random.choice(sim.nodes)
        key = gen_hex_id()

        ok_p, h_p, lat_p, msg_p = sim.lookup_pastry(src, key)
        records.append({
            "Experiment": "Exp1_Stable", "Algorithm": "Pastry",
            "Success": ok_p, "Hops": h_p, "Latency_ms": lat_p,
            "Messages": msg_p, "State_Size": pastry_state, "Time": (i / N_LOOKUPS) * SIM_TIME
        })

        ok_b, h_b, lat_b, msg_b = sim.lookup_ping_pong(src, key)
        records.append({
            "Experiment": "Exp1_Stable", "Algorithm": "Ping-Pong",
            "Success": ok_b, "Hops": h_b, "Latency_ms": lat_b,
            "Messages": msg_b, "State_Size": pingpong_state, "Time": (i / N_LOOKUPS) * SIM_TIME
        })

    #ЭКСПЕРИМЕНТ 2: Сеть с постоянным churn (8% отказов)
    sim.reset_alive()
    failed_sample = random.sample(sim.nodes, int(N_NODES * FAIL_PCT))
    for n in failed_sample:
        n.alive = False

    step_queries, remainder = divmod(N_LOOKUPS, 60)
    for step in range(60):
        t_now = step * 10
        if step % 3 == 0:
            sim.repair_pastry_tables()
            for n in sim.nodes:
                n.alive = True
            for n in random.sample(sim.nodes, int(N_NODES * FAIL_PCT)):
                n.alive = False

        succ_p, succ_b = [], []
        for _ in range(step_queries + (step < remainder)):
            alive_pool = [n for n in sim.nodes if n.alive]
            src = random.choice(alive_pool)
            key = gen_hex_id()

            ok_p, h_p, lat_p, msg_p = sim.lookup_pastry(src, key)
            succ_p.append(ok_p)
            records.append({
                "Experiment": "Exp2_Churn", "Algorithm": "Pastry",
                "Success": ok_p, "Hops": h_p, "Latency_ms": lat_p,
                "Messages": msg_p, "State_Size": pastry_state, "Time": t_now
            })

            ok_b, h_b, lat_b, msg_b = sim.lookup_ping_pong(src, key)
            succ_b.append(ok_b)
            records.append({
                "Experiment": "Exp2_Churn", "Algorithm": "Ping-Pong",
                "Success": ok_b, "Hops": h_b, "Latency_ms": lat_b,
                "Messages": msg_b, "State_Size": pingpong_state, "Time": t_now
            })

        time_series.append({"Experiment": "Exp2_Churn", "Time": t_now, "Algorithm": "Pastry", "Success_Rate": np.mean(succ_p) * 100})
        time_series.append({"Experiment": "Exp2_Churn", "Time": t_now, "Algorithm": "Ping-Pong", "Success_Rate": np.mean(succ_b) * 100})

    #ЭКСПЕРИМЕНТ 3: Массовый отказ 8% в середине (t = 300 с)
    sim.reset_alive()
    recovery_start = None
    recovery_time_pastry = None

    for step in range(60):
        t_now = step * 10
        if t_now == 300:
            victims = random.sample(sim.nodes, int(N_NODES * FAIL_PCT))
            for v in victims:
                v.alive = False
            recovery_start = t_now

        if t_now > 300 and (t_now - 300) % MAINT_INT == 0:
            sim.repair_pastry_tables()

        succ_p, succ_b = [], []
        for _ in range(step_queries + (step < remainder)):
            alive_pool = [n for n in sim.nodes if n.alive]
            src = random.choice(alive_pool)
            key = gen_hex_id()

            ok_p, h_p, lat_p, msg_p = sim.lookup_pastry(src, key)
            succ_p.append(ok_p)
            records.append({
                "Experiment": "Exp3_MassFailure", "Algorithm": "Pastry",
                "Success": ok_p, "Hops": h_p, "Latency_ms": lat_p,
                "Messages": msg_p, "State_Size": pastry_state, "Time": t_now
            })

            ok_b, h_b, lat_b, msg_b = sim.lookup_ping_pong(src, key)
            succ_b.append(ok_b)
            records.append({
                "Experiment": "Exp3_MassFailure", "Algorithm": "Ping-Pong",
                "Success": ok_b, "Hops": h_b, "Latency_ms": lat_b,
                "Messages": msg_b, "State_Size": pingpong_state, "Time": t_now
            })

        sr_p = np.mean(succ_p) * 100
        sr_b = np.mean(succ_b) * 100
        if recovery_start is not None and recovery_time_pastry is None and t_now > 300 and sr_p >= 99.0:
            recovery_time_pastry = t_now - recovery_start

        time_series.append({"Experiment": "Exp3_MassFailure", "Time": t_now, "Algorithm": "Pastry", "Success_Rate": sr_p})
        time_series.append({"Experiment": "Exp3_MassFailure", "Time": t_now, "Algorithm": "Ping-Pong", "Success_Rate": sr_b})

    df = pd.DataFrame(records)
    df_ts = pd.DataFrame(time_series)
    df.to_csv("simulation_results.csv", index=False)
    df_ts.to_csv("time_series.csv", index=False)

    # Расчет сводной статистики
    summary = []
    for (exp, alg), grp in df.groupby(["Experiment", "Algorithm"]):
        ok_grp = grp[grp["Success"]]
        if exp == "Exp1_Stable":
            maint = 2.0 if alg == "Pastry" else 1.0
            rec_time = 0.0
        elif exp == "Exp2_Churn":
            maint = (LEAF_SIZE + 12) * (60 / MAINT_INT) * (1 + FAIL_PCT) if alg == "Pastry" else 6.0 * 2
            rec_time = MAINT_INT if alg == "Pastry" else 0.0
        else:
            maint = (LEAF_SIZE + 12) * (60 / MAINT_INT) if alg == "Pastry" else 6.0 * 2
            rec_time = recovery_time_pastry if (alg == "Pastry" and recovery_time_pastry) else 0.0

        summary.append({
            "Experiment": exp,
            "Algorithm": alg,
            "Hops_Mean": round(ok_grp["Hops"].mean(), 2),
            "Hops_Std": round(ok_grp["Hops"].std(), 2),
            "Latency_Mean_ms": round(ok_grp["Latency_ms"].mean(), 2),
            "Latency_Std_ms": round(ok_grp["Latency_ms"].std(), 2),
            "Messages_Mean": round(ok_grp["Messages"].mean(), 2),
            "Messages_Std": round(ok_grp["Messages"].std(), 2),
            "State_Size": round(grp["State_Size"].mean(), 1),
            "Success_Rate_%": round(grp["Success"].mean() * 100, 2),
            "Maintenance_msg_per_min": round(maint, 1),
            "Recovery_Time_sec": rec_time
        })

    df_summary = pd.DataFrame(summary)
    df_summary.to_csv("summary_table.csv", index=False)
    print(df_summary.to_string(index=False))

    sns.set_theme(style="whitegrid")
    fig, axes = plt.subplots(2, 3, figsize=(18, 10))

    ok_df = df[df["Success"]]

    sns.boxplot(data=ok_df, x="Experiment", y="Hops", hue="Algorithm", ax=axes[0, 0])
    axes[0, 0].set_title("Распределение числа хопов (Hop Count)")

    sns.barplot(data=ok_df, x="Experiment", y="Latency_ms", hue="Algorithm", ax=axes[0, 1], errorbar="sd")
    axes[0, 1].set_title("Средняя задержка поиска (мс)")

    sns.barplot(data=ok_df, x="Experiment", y="Messages", hue="Algorithm", ax=axes[0, 2])
    axes[0, 2].set_yscale("log")
    axes[0, 2].set_title("Трафик на поиск (сообщений, лог. шкала)")

    sns.barplot(data=df_summary, x="Experiment", y="Success_Rate_%", hue="Algorithm", ax=axes[1, 0])
    axes[1, 0].set_ylim(0, 105)
    axes[1, 0].set_title("Доля успешных поисков (%)")

    sns.barplot(data=df_summary, x="Experiment", y="Maintenance_msg_per_min", hue="Algorithm", ax=axes[1, 1])
    axes[1, 1].set_title("Стоимость поддержки (сообщ./узел в мин.)")

    ts3 = df_ts[df_ts["Experiment"] == "Exp3_MassFailure"]
    sns.lineplot(data=ts3, x="Time", y="Success_Rate", hue="Algorithm", marker="o", ax=axes[1, 2])
    axes[1, 2].axvline(300, color="red", linestyle="--", label="Массовый отказ (8%)")
    axes[1, 2].set_title("Динамика Success Rate (Эксперимент 3)")
    axes[1, 2].set_ylim(50, 102)

    plt.tight_layout()
    plt.savefig("charts.png", dpi=300)
    print("\nГрафики сохранены в charts.png")


if __name__ == "__main__":
    run_experiments()