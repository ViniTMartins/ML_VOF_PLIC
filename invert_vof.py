import csv
import sys
import os

VOF_COLS = ["v00", "v01", "v02", "v10", "v11", "v12", "v20", "v21", "v22"]
NORMAL_COLS = ["normalx", "normaly"]
KAPPA_COL = "kappa"


def invert_csv(input_path: str):
    with open(input_path, newline="") as infile:
        reader = csv.DictReader(infile)
        fieldnames = reader.fieldnames

        inverted_rows = []
        for row in reader:
            inverted = dict(row)

            for col in VOF_COLS:
                val = float(inverted[col])
                inverted[col] = 1.0 - val if val != -1.0 else -1.0

            for col in NORMAL_COLS:
                val = float(inverted[col])
                inverted[col] = -val

            kappa = float(inverted[KAPPA_COL])
            inverted[KAPPA_COL] = kappa

            inverted_rows.append(inverted)

    with open(input_path, "a", newline="") as outfile:
        writer = csv.DictWriter(outfile, fieldnames=fieldnames)
        writer.writerows(inverted_rows)

    print(f"Done. {len(inverted_rows)} inverted rows appended to '{input_path}'.")


if __name__ == "__main__":

        invert_csv("data.csv")
        invert_csv("validation.csv")