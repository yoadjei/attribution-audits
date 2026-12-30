import pandas as pd

d = pd.read_csv("benchmark.csv")
print(
    d.groupby(["set", "method"])
    .agg(
        rows=("result", "size"),
        open=("result", lambda x: sum(x == 0)),
        nodes=("nodes", "median"),
        maximum=("nodes", "max"),
        us=("us", "median"),
        total=("us", "sum"),
        root=("nodes", lambda x: sum(x == 1)),
    )
    .round(2)
)
print(
    d.query('method=="chord" and set=="scale"')
    .groupby("p")[["us", "enum_us", "peak_kib"]]
    .median()
    .round(1)
)
print(
    d.query('method=="chord" and set=="hard"')
    .groupby("p")[["us", "enum_us", "nodes"]]
    .median()
    .round(1)
)
