"""Finite-value summaries and CSV output."""
import csv
import numpy as np

def mean_se(a):
    a = np.asarray(a)
    good = np.isfinite(a)
    count = good.sum(axis=0)
    total = np.where(good,a,0).sum(axis=0)
    mean = np.divide(total,count,out=np.full(total.shape,np.nan),where=count>0)
    ss = np.where(good,(a-mean)**2,0).sum(axis=0)
    se = np.sqrt(np.divide(ss,count*(count-1),out=np.full(total.shape,np.nan),where=count>1))
    return mean,se

def csv_write(path, rows):
    if rows:
        with path.open('w',newline='') as f:
            writer = csv.DictWriter(f,fieldnames=list(rows[0]))
            writer.writeheader(); writer.writerows(rows)
