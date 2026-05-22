import polars as pl

df = pl.read_parquet("NF-CSE-CIC-IDS2018-V2.parquet")

print("1. Первичный анализ")
print(f"Форма датасета: {df.shape}") 
print("Типы последних пяти колонок:")
print(df.select(pl.all().last()).dtypes)  

for col in df.columns[-5:]:
    print(f"{col}: {df[col].dtype}")

print("Уникальные значения в Label:", df["Label"].unique().to_list())
print("Уникальные значения в Attack:", df["Attack"].unique().to_list())

print("\n2. Распределение по меткам")
label_counts = df.group_by("Label").agg(pl.len()).to_pandas()
print(label_counts)
total = df.height
benign = df.filter(pl.col("Label") == 0).height
attack = df.filter(pl.col("Label") != 0).height
print(f"Benign: {benign} ({benign/total*100:.2f}%)")
print(f"Attack: {attack} ({attack/total*100:.2f}%)")

df = df.with_columns(
    (pl.col("Label") != 0).cast(pl.Int32).alias("is_attack")
)

attack_df = df.filter(pl.col("Label") != 0)
agg_by_attack = attack_df.group_by("Attack").agg([
    pl.mean("FLOW_DURATION_MILLISECONDS").alias("avg_duration"),
    pl.mean("IN_BYTES").alias("avg_in_bytes"),
    pl.len().alias("count")
]).sort("avg_in_bytes", descending=True)
print("\n=== 4. Агрегация по типам атак ===")
print(agg_by_attack.head())

top3 = agg_by_attack.head(3)
print("\n5. Топ-3 атаки по avg_in_bytes")
print(top3.select(["Attack", "avg_in_bytes"]))

print("\n6. Распределение по протоколам")
proto_dist = df.group_by("PROTOCOL").agg(pl.len()).sort("PROTOCOL")
print("Общее распределение по PROTOCOL:")
print(proto_dist)
benign_proto = df.filter(pl.col("Label") == 0).group_by("PROTOCOL").agg(pl.len()).sort("PROTOCOL")
print("\nРаспределение по PROTOCOL для Benign:")
print(benign_proto)
attack_proto = df.filter(pl.col("Label") != 0).group_by(["Attack", "PROTOCOL"]).agg(pl.len()).sort(["Attack", "PROTOCOL"])
print("\nРаспределение по PROTOCOL для Attack (с разбивкой по типам атак):")
print(attack_proto.head(10))  # ограничим
# Сравнение
benign_proto_frac = benign_proto.with_columns((pl.col("len") / benign_proto["len"].sum()).alias("frac"))
attack_proto_frac = df.filter(pl.col("Label") != 0).group_by("PROTOCOL").agg(pl.len()).with_columns((pl.col("len") / pl.col("len").sum()).alias("frac"))
print("\nСравнение долей протоколов Benign vs Attack:")
print("Benign:")
print(benign_proto_frac.select(["PROTOCOL", "frac"]))
print("Attack:")
print(attack_proto_frac.select(["PROTOCOL", "frac"]))

metrics = df.group_by("is_attack").agg([
    pl.mean("IN_BYTES").alias("avg_in_bytes"),
    pl.mean("OUT_BYTES").alias("avg_out_bytes"),
    pl.mean("FLOW_DURATION_MILLISECONDS").alias("avg_duration"),
    pl.len().alias("count")
])
print("\n7. Сравнение метрик Benign (is_attack=0) vs Attack (is_attack=1)")
print(metrics)

if "IN_PKTS" not in df.columns or "OUT_PKTS" not in df.columns:
    print("ВНИМАНИЕ: колонки отсутствуют. Эвристика не будет работать.")
else:
    df = df.with_columns(
        (pl.col("IN_BYTES") / (pl.col("OUT_BYTES") + 1)).alias("bytes_ratio")
    )
    df = df.with_columns(
        (
            (pl.col("bytes_ratio") > 10) &
            (pl.col("FLOW_DURATION_MILLISECONDS") < 500) &
            (pl.col("IN_PKTS") > 10)
        ).cast(pl.Int32).alias("is_suspicious")
    )
    flagged = df.filter(pl.col("is_suspicious") == 1).height
    true_attacks = df.filter((pl.col("is_suspicious") == 1) & (pl.col("Label") != 0)).height
    precision = true_attacks / flagged if flagged > 0 else 0
    print("\n8. Эвристика детектирования")
    print(f"Записей с is_suspicious == 1: {flagged}")
    print(f"Из них реальных атак: {true_attacks}")
    print(f"Точность эвристики: {precision:.4f}")

agg_by_attack.write_parquet("attack_summary_by_type.parquet")
print("\nФайл attack_summary_by_type.parquet сохранён.")