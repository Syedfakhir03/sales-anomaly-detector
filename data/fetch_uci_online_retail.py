"""Downloads REAL sales data and turns it into daily revenue: data/uci_daily_sales.csv

Source: "Online Retail II", UCI Machine Learning Repository (CC BY 4.0).
https://archive.ics.uci.edu/dataset/502/online+retail+ii
About 1 million real transactions from a UK online gift retailer, Dec 2009 to Dec 2011.

Run: python data/fetch_uci_online_retail.py
     (or pass the path of an online_retail_II.xlsx you already downloaded)
"""
import io
import sys
import urllib.request
import zipfile
import pandas as pd

URL = "https://archive.ics.uci.edu/static/public/502/online+retail+ii.zip"
OUT = "data/uci_daily_sales.csv"


def daily_revenue(tx):
    """Transactions -> one row per trading day with total revenue in GBP."""
    tx = tx[~tx["Invoice"].astype(str).str.startswith("C")]   # 'C' invoices are cancellations
    tx = tx[(tx["Quantity"] > 0) & (tx["Price"] > 0)]          # drop returns, adjustments, free items
    revenue = (tx["Quantity"] * tx["Price"]).groupby(tx["InvoiceDate"].dt.normalize()).sum()
    # Only days the shop traded: it is closed on Saturdays and over Christmas, and a closed day is not an anomaly.
    return revenue.rename("revenue").rename_axis("date").round(2).reset_index()


if __name__ == "__main__":
    if len(sys.argv) > 1:
        xlsx = sys.argv[1]
    else:
        print("Downloading about 45 MB from UCI...")
        zipped = zipfile.ZipFile(io.BytesIO(urllib.request.urlopen(URL).read()))
        xlsx = io.BytesIO(zipped.read(next(n for n in zipped.namelist() if n.endswith(".xlsx"))))
    print("Reading the Excel file (takes a minute or two)...")
    tx = pd.concat(pd.read_excel(xlsx, sheet_name=None).values())  # two sheets: 2009-10 and 2010-11
    daily = daily_revenue(tx)
    daily.to_csv(OUT, index=False)
    print(f"Wrote {OUT}: {len(daily)} trading days, {daily['date'].min().date()} to {daily['date'].max().date()}")
