import pickle
from pathlib import Path

import pandas as pd


class TargetReader(pickle.Unpickler):
    # Permit the table and array types present in the two v1d snapshots only.
    def find_class(self, module, name):
        if (module, name) == ("pandas.core.indexes.numeric", "Int64Index"):
            return pd.Index
        if (module, name) not in {
            ("pandas.core.frame", "DataFrame"),
            ("pandas.core.internals.managers", "BlockManager"),
            ("pandas._libs.internals", "_unpickle_block"),
            ("pandas._libs.arrays", "__pyx_unpickle_NDArrayBacked"),
            ("pandas.core.arrays.datetimes", "DatetimeArray"),
            ("numpy", "dtype"),
            ("numpy.core.multiarray", "_reconstruct"),
            ("numpy", "ndarray"),
            ("builtins", "slice"),
            ("pandas.core.indexes.base", "_new_Index"),
            ("pandas.core.indexes.base", "Index"),
            ("datetime", "date"),
        }:
            raise ValueError((module, name))
        return super().find_class(module, name)


def targets(path):
    with open(path, "rb") as f:
        return TargetReader(f).load()


def extract(
    path=Path("source/optimisation/optimisation_results/3d_v1d"),
    locations=Path("data/optimisation_hds_targets-optimisation_period.p"),
):
    import hashlib
    from io import StringIO

    if (
        hashlib.sha256(locations.read_bytes()).hexdigest()
        != "f555f92f8fcc7ab56ed8040148c10f9573ac91ede1070440f9eb0f63a5a741e0"
    ):
        raise ValueError("Unexpected survey file. Use the pinned ORC release.")
    t = targets(locations)
    obs = pd.read_csv(
        StringIO(
            (path / "opt.pst")
            .read_text()
            .split("* observation data")[1]
            .split("* ")[0]
            .strip()
        ),
        sep=r"\s+",
        names=["name", "measured", "weight", "group"],
    )
    res = pd.read_csv(path / "opt.res", sep=r"\s+", na_values=["na"]).rename(
        columns={"Name": "name", "Measurement_sd": "sigma", "Modelled": "pest_sim"}
    )
    obs = obs.merge(res[["name", "sigma", "pest_sim"]], on="name", validate="1:1")
    assert len(obs) == 1872 and obs.sigma[obs.weight > 0].gt(0).all()
    heads = t.merge(obs, on=["name", "group"], validate="1:1")
    assert len(heads) == 1603 and abs(heads.measured - heads["head"]).max() < 1e-7
    # The archived output reader indexes one head per stress period, regardless
    # of each observation's nominal day within the week.
    heads["site"] = heads.name.str.rsplit("_", n=1).str[0]
    heads["saved_step"] = 4
    heads.rename(columns={"use_datetime": "model_date", "nstp": "nominal_step"}).drop(
        columns="head"
    ).to_csv("heads.csv", index=False, float_format="%.12g")
    obs[~obs.name.isin(heads.name)].to_csv(
        "other_targets.csv", index=False, float_format="%.12g"
    )
    counts = heads.groupby("group").agg(
        rows=("name", "size"),
        sites=("site", "nunique"),
        positive=("weight", lambda a: (a > 0).sum()),
    )
    print(counts)


if __name__ == "__main__":
    extract()
