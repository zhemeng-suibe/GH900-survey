from pathlib import Path
import re

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


BASE_DIR = Path(__file__).resolve().parent
PROJECT_DIR = BASE_DIR.parent
OUTPUT_DIR = BASE_DIR / "output"
INPUT_FILE = PROJECT_DIR / "孟哲_第一次作业_25368069" / "cleaned_data.csv"
Q3_INPUT_FILE = PROJECT_DIR / "孟哲_第一次作业_25368069" / "multi_choice_binary.csv"
Q3_OUTPUT_FILE = OUTPUT_DIR / "desc_q3.png"
Q6_INPUT_FILE = PROJECT_DIR / "孟哲_第一次作业_25368069" / "q6_ranked.csv"
SUMMARY_OUTPUT_FILE = OUTPUT_DIR / "descriptive_summary.csv"

MULTI_CHOICE_QUESTIONS = {
    "q7": {"prefix": "7、", "title": "Q7 选择实践成果类型的主要原因", "output": OUTPUT_DIR / "desc_q7.png"},
    "q8": {"prefix": "8、", "title": "Q8 不适合作为学位论文替代形式", "output": OUTPUT_DIR / "desc_q8.png"},
    "q11": {"prefix": "11、", "title": "Q11 当前最担心的问题", "output": OUTPUT_DIR / "desc_q11.png"},
    "q12": {"prefix": "12、", "title": "Q12 制定实践成果分类标准的重点因素", "output": OUTPUT_DIR / "desc_q12.png"},
    "q13": {"prefix": "13、", "title": "Q13 希望学院提供的支持工具", "output": OUTPUT_DIR / "desc_q13.png"},
}

SINGLE_CHOICE_QUESTIONS = {
    "q1": {
        "prefix": "1、",
        "title": "Q1 年级分布",
        "output": OUTPUT_DIR / "desc_q1.png",
    },
    "q2": {
        "prefix": "2、",
        "title": "Q2 企业实习或实践项目经历",
        "output": OUTPUT_DIR / "desc_q2.png",
    },
    "q4": {
        "prefix": "4、",
        "title": "Q4 学位法政策了解情况",
        "output": OUTPUT_DIR / "desc_q4.png",
    },
    "q5": {
        "prefix": "5、",
        "title": "Q5 本校MIB实践成果要求了解情况",
        "output": OUTPUT_DIR / "desc_q5.png",
    },
}


def configure_chinese_font():
    plt.rcParams["font.sans-serif"] = [
        "Microsoft YaHei",
        "SimHei",
        "Arial Unicode MS",
        "DejaVu Sans",
    ]
    plt.rcParams["axes.unicode_minus"] = False


def find_question_column(df, prefix):
    matches = [column for column in df.columns if str(column).startswith(prefix)]
    if len(matches) != 1:
        raise ValueError(f"题目前缀 {prefix!r} 匹配到 {len(matches)} 列: {matches}")
    return matches[0]


def compact_label(label):
    label = str(label).replace("\n", " ").strip()
    label = label.split("—")[-1].strip()
    label = re.sub(r"^\d+、", "", label).strip()
    return label


def split_ranked_options(cell):
    return [option.strip() for option in re.split(r"[→┋]", str(cell)) if option.strip()]


def frequency_table(series):
    counts = series.fillna("缺失").astype(str).value_counts(dropna=False)
    total = counts.sum()
    return pd.DataFrame(
        {
            "选项": counts.index,
            "频数": counts.values,
            "占比": counts.values / total,
        }
    )


def plot_bar_and_pie(table, title, output_path):
    fig, axes = plt.subplots(1, 2, figsize=(14, 6), gridspec_kw={"width_ratios": [1.25, 1]})

    bar_ax = axes[0]
    pie_ax = axes[1]

    bar_ax.bar(table["选项"], table["频数"], color="#4C78A8")
    bar_ax.set_title(f"{title} - 频数")
    bar_ax.set_xlabel("选项")
    bar_ax.set_ylabel("频数")
    bar_ax.tick_params(axis="x", labelrotation=30)

    for tick_label in bar_ax.get_xticklabels():
        tick_label.set_horizontalalignment("right")

    for index, value in enumerate(table["频数"]):
        bar_ax.text(index, value, str(value), ha="center", va="bottom", fontsize=9)

    pie_ax.pie(
        table["频数"],
        labels=table["选项"],
        autopct="%1.1f%%",
        startangle=90,
        counterclock=False,
        textprops={"fontsize": 9},
    )
    pie_ax.set_title(f"{title} - 占比")

    fig.suptitle(title, fontsize=15)
    fig.tight_layout()
    fig.savefig(output_path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def q3_selection_rate_table(df):
    q3_columns = [column for column in df.columns if str(column).startswith("3、")]
    if not q3_columns:
        raise ValueError("未找到Q3相关列")

    q3_df = df[q3_columns].copy()
    numeric_df = q3_df.apply(pd.to_numeric, errors="coerce")
    is_binary_wide = len(q3_columns) > 1 and numeric_df.notna().all().all()

    if is_binary_wide:
        counts = numeric_df.sum().sort_values(ascending=False)
        options = [str(column).split("—")[-1].strip() for column in counts.index]
    else:
        option_counts = {}
        q3_series = q3_df.iloc[:, 0].dropna().astype(str)
        for cell in q3_series:
            for option in cell.split("┋"):
                option = option.strip()
                if option:
                    option_counts[option] = option_counts.get(option, 0) + 1
        counts = pd.Series(option_counts).sort_values(ascending=False)
        options = counts.index.tolist()

    total = len(df)
    return pd.DataFrame(
        {
            "选项": options,
            "选择人数": counts.values,
            "选择率": counts.values / total,
        }
    )


def plot_q3_horizontal_bar(table, output_path):
    output_path.parent.mkdir(parents=True, exist_ok=True)

    plot_table = table.sort_values("选择率", ascending=True)
    fig_height = max(5, 0.55 * len(plot_table) + 1.5)
    fig, ax = plt.subplots(figsize=(12, fig_height))

    ax.barh(plot_table["选项"], plot_table["选择率"] * 100, color="#59A14F")
    ax.set_title("Q3 实习/实践中产出材料选择率")
    ax.set_xlabel("选择率（%）")
    ax.set_ylabel("选项")
    ax.set_xlim(0, max(100, plot_table["选择率"].max() * 110))

    for index, (_, row) in enumerate(plot_table.iterrows()):
        ax.text(
            row["选择率"] * 100 + 1,
            index,
            f"{row['选择率']:.1%}（{int(row['选择人数'])}人）",
            va="center",
            fontsize=9,
        )

    fig.tight_layout()
    fig.savefig(output_path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def plot_selection_rate_horizontal_bar(table, title, output_path):
    output_path.parent.mkdir(parents=True, exist_ok=True)

    plot_table = table.sort_values("选择率", ascending=True)
    fig_height = max(5, 0.55 * len(plot_table) + 1.5)
    fig, ax = plt.subplots(figsize=(12, fig_height))

    ax.barh(plot_table["选项"], plot_table["选择率"] * 100, color="#59A14F")
    ax.set_title(title)
    ax.set_xlabel("选择率（%）")
    ax.set_ylabel("选项")
    ax.set_xlim(0, max(100, plot_table["选择率"].max() * 110))

    for index, (_, row) in enumerate(plot_table.iterrows()):
        ax.text(
            row["选择率"] * 100 + 1,
            index,
            f"{row['选择率']:.1%}（{int(row['选择人数'])}人）",
            va="center",
            fontsize=9,
        )

    fig.tight_layout()
    fig.savefig(output_path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def plot_q6_weighted_bar(table, output_path):
    output_path.parent.mkdir(parents=True, exist_ok=True)

    plot_table = table.sort_values("得分", ascending=False)
    fig, ax = plt.subplots(figsize=(13, 6))
    ax.bar(plot_table["选项"], plot_table["得分"], color="#F28E2B")
    ax.set_title("Q6 实践成果形式加权偏好得分")
    ax.set_xlabel("实践成果形式")
    ax.set_ylabel("加权得分")
    ax.tick_params(axis="x", labelrotation=30)

    for tick_label in ax.get_xticklabels():
        tick_label.set_horizontalalignment("right")

    for index, value in enumerate(plot_table["得分"]):
        ax.text(index, value, f"{int(value)}", ha="center", va="bottom", fontsize=9)

    fig.tight_layout()
    fig.savefig(output_path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def plot_q9_radar_and_box(df, output_path):
    output_path.parent.mkdir(parents=True, exist_ok=True)

    columns = [column for column in df.columns if str(column).startswith("9、")]
    labels = [compact_label(column) for column in columns]
    values = [pd.to_numeric(df[column], errors="coerce").dropna() for column in columns]
    means = [series.mean() for series in values]

    angles = np.linspace(0, 2 * np.pi, len(labels), endpoint=False).tolist()
    radar_values = means + means[:1]
    radar_angles = angles + angles[:1]

    fig = plt.figure(figsize=(15, 7))
    radar_ax = fig.add_subplot(1, 2, 1, polar=True)
    box_ax = fig.add_subplot(1, 2, 2)

    radar_ax.plot(radar_angles, radar_values, color="#4C78A8", linewidth=2)
    radar_ax.fill(radar_angles, radar_values, color="#4C78A8", alpha=0.18)
    radar_ax.set_xticks(angles)
    radar_ax.set_xticklabels(labels, fontsize=8)
    radar_ax.set_ylim(1, 5)
    radar_ax.set_yticks([1, 2, 3, 4, 5])
    radar_ax.set_title("均值雷达图")

    box_ax.boxplot(values, tick_labels=labels, showmeans=True)
    box_ax.set_title("分布箱线图")
    box_ax.set_ylabel("评分（1-5分）")
    box_ax.set_ylim(1, 5)
    box_ax.tick_params(axis="x", labelrotation=45)
    for tick_label in box_ax.get_xticklabels():
        tick_label.set_horizontalalignment("right")

    fig.suptitle("Q9 高质量实践成果评价维度重要性")
    fig.tight_layout()
    fig.savefig(output_path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def plot_q10_stacked_bar(table, output_path):
    output_path.parent.mkdir(parents=True, exist_ok=True)

    plot_table = table.copy()
    total = plot_table["均值"].sum()
    plot_table["占比"] = plot_table["均值"] / total if total else 0

    fig, ax = plt.subplots(figsize=(13, 3.8))
    left = 0
    colors = ["#4C78A8", "#F28E2B", "#59A14F", "#E15759", "#B07AA1"]
    for index, (_, row) in enumerate(plot_table.iterrows()):
        value = row["均值"]
        ax.barh(["平均权重"], [value], left=left, color=colors[index % len(colors)], label=row["维度"])
        if value >= 5:
            ax.text(left + value / 2, 0, f"{value:.1f}%", ha="center", va="center", color="white", fontsize=9)
        left += value

    ax.set_title("Q10 各评价主体平均权重")
    ax.set_xlabel("平均权重（%）")
    ax.set_xlim(0, max(100, left * 1.05))
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.18), ncol=3)

    fig.tight_layout()
    fig.savefig(output_path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def main():
    configure_chinese_font()

    if not INPUT_FILE.exists():
        raise FileNotFoundError(f"未找到输入文件: {INPUT_FILE}")

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    df = pd.read_csv(INPUT_FILE, encoding="utf-8-sig")

    for question_id, config in SINGLE_CHOICE_QUESTIONS.items():
        column = find_question_column(df, config["prefix"])
        table = frequency_table(df[column])
        plot_bar_and_pie(table, config["title"], config["output"])
        print(f"{question_id.upper()} 已生成: {config['output']}")

    if not Q3_INPUT_FILE.exists():
        raise FileNotFoundError(f"未找到输入文件: {Q3_INPUT_FILE}")

    q3_df = pd.read_csv(Q3_INPUT_FILE, encoding="utf-8-sig")
    q3_table = q3_selection_rate_table(q3_df)
    plot_q3_horizontal_bar(q3_table, Q3_OUTPUT_FILE)
    print(f"Q3 已生成: {Q3_OUTPUT_FILE}")

    q6_table = q6_weighted_score_table(df)
    plot_q6_weighted_bar(q6_table, OUTPUT_DIR / "desc_q6.png")
    print(f"Q6 已生成: {OUTPUT_DIR / 'desc_q6.png'}")

    for question_id, config in MULTI_CHOICE_QUESTIONS.items():
        table = multi_choice_selection_rate_table(q3_df, config["prefix"])
        plot_selection_rate_horizontal_bar(table, config["title"], config["output"])
        print(f"{question_id.upper()} 已生成: {config['output']}")

    plot_q9_radar_and_box(df, OUTPUT_DIR / "desc_q9.png")
    print(f"Q9 已生成: {OUTPUT_DIR / 'desc_q9.png'}")

    q10_table = weight_summary_table(df)
    plot_q10_stacked_bar(q10_table, OUTPUT_DIR / "desc_q10.png")
    print(f"Q10 已生成: {OUTPUT_DIR / 'desc_q10.png'}")

    summary_df = generate_descriptive_summary(df, q3_df)
    SUMMARY_OUTPUT_FILE.parent.mkdir(parents=True, exist_ok=True)
    summary_df.to_csv(SUMMARY_OUTPUT_FILE, index=False, encoding="utf-8-sig")
    print(f"描述性统计汇总表已生成: {SUMMARY_OUTPUT_FILE}")


def add_rows(rows, question, statistic_type, table, percent_column=None):
    for _, row in table.iterrows():
        rows.append(
            {
                "题号": question,
                "统计类型": statistic_type,
                "项目": row.get("选项", row.get("维度", "")),
                "频数/人数": row.get("频数", row.get("选择人数", "")),
                "均值": row.get("均值", ""),
                "比例/选择率": row.get(percent_column, "") if percent_column else "",
                "得分": row.get("得分", ""),
                "有效样本数": row.get("有效样本数", ""),
            }
        )


def multi_choice_selection_rate_table(df, prefix):
    columns = [column for column in df.columns if str(column).startswith(prefix)]
    if not columns:
        return pd.DataFrame(columns=["选项", "选择人数", "选择率", "有效样本数"])

    selected_df = df[columns].copy()
    numeric_df = selected_df.apply(pd.to_numeric, errors="coerce")
    is_binary_wide = len(columns) > 1 and numeric_df.notna().all().all()

    if is_binary_wide:
        counts = numeric_df.sum().sort_values(ascending=False)
        options = [str(column).split("—")[-1].strip() for column in counts.index]
    else:
        option_counts = {}
        series = selected_df.iloc[:, 0].dropna().astype(str)
        for cell in series:
            for option in cell.split("┋"):
                option = option.strip()
                if option:
                    option_counts[option] = option_counts.get(option, 0) + 1
        counts = pd.Series(option_counts).sort_values(ascending=False)
        options = counts.index.tolist()

    total = len(df)
    return pd.DataFrame(
        {
            "选项": options,
            "选择人数": counts.values,
            "选择率": counts.values / total,
            "有效样本数": total,
        }
    )


def likert_summary_table(df):
    columns = [column for column in df.columns if str(column).startswith("9、")]
    rows = []
    for column in columns:
        values = pd.to_numeric(df[column], errors="coerce")
        valid_values = values.dropna()
        dimension = compact_label(column)
        rows.append(
            {
                "维度": dimension,
                "均值": valid_values.mean(),
                "有效样本数": len(valid_values),
            }
        )
    return pd.DataFrame(rows)


def weight_summary_table(df):
    columns = [column for column in df.columns if str(column).startswith("10、")]
    rows = []
    for column in columns:
        values = pd.to_numeric(df[column], errors="coerce")
        valid_values = values.dropna()
        subject = compact_label(column)
        rows.append(
            {
                "维度": subject,
                "均值": valid_values.mean(),
                "有效样本数": len(valid_values),
            }
        )
    return pd.DataFrame(rows)


def q6_weighted_score_table(df):
    if Q6_INPUT_FILE.exists():
        q6_df = pd.read_csv(Q6_INPUT_FILE, encoding="utf-8-sig")
        rank_columns = ["第1选", "第2选", "第3选"]
        if all(column in q6_df.columns for column in rank_columns) and q6_df[rank_columns].notna().any().any():
            weights = {"第1选": 3, "第2选": 2, "第3选": 1}
            scores = {}
            for column, weight in weights.items():
                for option in q6_df[column].dropna().astype(str):
                    option = option.strip()
                    if option:
                        scores[option] = scores.get(option, 0) + weight
            return pd.DataFrame(
                {"选项": list(scores.keys()), "得分": list(scores.values()), "有效样本数": len(q6_df)}
            ).sort_values("得分", ascending=False)

    q6_columns = [column for column in df.columns if str(column).startswith("6、")]
    if not q6_columns:
        return pd.DataFrame(columns=["选项", "得分", "有效样本数"])

    scores = {}
    for cell in df[q6_columns[0]].dropna().astype(str):
        options = split_ranked_options(cell)
        for index, option in enumerate(options[:3]):
            scores[option] = scores.get(option, 0) + (3 - index)

    return pd.DataFrame(
        {"选项": list(scores.keys()), "得分": list(scores.values()), "有效样本数": len(df)}
    ).sort_values("得分", ascending=False)


def generate_descriptive_summary(cleaned_df, multi_choice_df):
    rows = []

    for question_id, config in SINGLE_CHOICE_QUESTIONS.items():
        column = find_question_column(cleaned_df, config["prefix"])
        table = frequency_table(cleaned_df[column])
        table["有效样本数"] = len(cleaned_df)
        add_rows(rows, question_id.upper(), "频率", table, "占比")

    for question, prefix in {
        "Q3": "3、",
        "Q7": "7、",
        "Q8": "8、",
        "Q11": "11、",
        "Q12": "12、",
        "Q13": "13、",
    }.items():
        table = multi_choice_selection_rate_table(multi_choice_df, prefix)
        add_rows(rows, question, "选择率", table, "选择率")

    add_rows(rows, "Q9", "李克特均值", likert_summary_table(cleaned_df))
    add_rows(rows, "Q10", "均值权重", weight_summary_table(cleaned_df))
    add_rows(rows, "Q6", "排序加权得分", q6_weighted_score_table(cleaned_df))

    return pd.DataFrame(rows)


if __name__ == "__main__":
    main()