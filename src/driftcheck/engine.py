import math
import numpy as np
import pandas as pd
from scipy import stats
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import train_test_split

SEED=42
ALPHA=0.05
EPSILON=0.0001   # stands in for an empty group's share, so PSI never takes log(0)
FEW_VALUES=10    # number columns with this many distinct values or fewer are treated like categories


def psi(table):  # how big the change is; table = [old counts, new counts]
	old_total=sum(table[0])
	new_total=sum(table[1])
	shares=[]
	for i in range(len(table[0])):
		o=table[0][i]/old_total or EPSILON  # count -> share; a 0 share would break the log, so it becomes EPSILON
		n=table[1][i]/new_total or EPSILON
		shares.append((n-o)*math.log(n/o))
	return sum(shares)


def psi_size(value):  # the usual rule of thumb: below 0.1 small, 0.1 to 0.2 moderate, above 0.2 large
	if value<0.1:
		return "small"
	if value<=0.2:
		return "moderate"
	return "large"


def number_groups(old, new):  # 10 groups of 10% of the old values each; the outer edges catch anything beyond
	edges=np.unique(np.quantile(old, np.linspace(0, 1, 11)))  # unique: repeated values can make two edges equal
	edges[0]=-np.inf
	edges[-1]=np.inf
	return [list(np.histogram(old, edges)[0]), list(np.histogram(new, edges)[0])]


def category_counts(old, new):  # counts every category seen in either file
	old=list(old)
	new=list(new)
	cats=sorted(set(old) | set(new), key=str)
	return [[old.count(c) for c in cats], [new.count(c) for c in cats]]


def psi_chance(old, new, groups, rounds=200):  # the PSI that chance alone reaches with files this size
	rng=np.random.default_rng(SEED)
	both=np.concatenate([old, new])
	values=[]
	for _ in range(rounds):  # mix the two files, split them again at random, measure PSI
		mixed=rng.permutation(both)
		values.append(psi(groups(mixed[:len(old)], mixed[len(old):])))
	return np.percentile(values, 95)  # 95 out of 100 random splits stay below this


def adjust(p_values, method="holm"):  # multiple-testing correction: "holm" (default), "bh" or "none"
	p=np.asarray(p_values, dtype=float)
	m=len(p)
	if method=="none" or m==0:
		return p
	order=np.argsort(p)
	if method=="holm":  # smallest p times m, next times m-1, ..., never going down
		fixed=np.maximum.accumulate((m-np.arange(m))*p[order])
	elif method=="bh":  # Benjamini-Hochberg: p times m/rank, never going up from the largest
		fixed=np.minimum.accumulate((p[order]*m/np.arange(1, m+1))[::-1])[::-1]
	else:
		raise ValueError("correction must be 'holm', 'bh' or 'none'")
	out=np.empty(m)
	out[order]=np.minimum(fixed, 1)
	return out


def column_tests(old_df, new_df):  # KS for number columns, chi-square for text and few-valued columns, PSI for all
	results=[]
	for col in old_df.columns:
		old=old_df[col].dropna()
		new=new_df[col].dropna()
		numeric=pd.api.types.is_numeric_dtype(old) and pd.api.types.is_numeric_dtype(new)
		if numeric and pd.concat([old, new]).nunique()>FEW_VALUES:
			test="KS"
			p=stats.ks_2samp(old, new).pvalue
			groups=number_groups
			table=groups(old, new)
		else:
			test="Chi2"
			groups=category_counts
			table=groups(old, new)
			p=stats.chi2_contingency(table).pvalue if len(table[0])>1 else 1.0  # one category in both files = nothing to compare
		value=psi(table)
		chance=psi_chance(old.to_numpy(), new.to_numpy(), groups)
		results.append({
			"column": col, "test": test, "p_value": p, "psi": value, "size": psi_size(value),
			"psi_chance": chance,  # a PSI at or below this could be luck; small files give a high chance level
			"old_mean": old.mean() if numeric else np.nan,  # the direction of the change, for number columns
			"new_mean": new.mean() if numeric else np.nan,
		})
	return pd.DataFrame(results)


def to_numbers(old_df, new_df):  # old rows on top, new below; text -> yes/no columns, gaps -> median, same scale for all
	both=pd.get_dummies(pd.concat([old_df, new_df])).astype(float)
	both=both.fillna(both.median())
	spread=both.std().replace(0, 1)  # a column with one value everywhere would divide by 0
	return (both-both.mean())/spread


def classifier_test(both, n_old):  # can a model tell old rows (0) from new (1)? AUC 0.5 = no, 1 = easily
	rows=both.to_numpy()
	labels=np.array([0]*n_old+[1]*(len(rows)-n_old))
	# train on one half, score the other half; the scores of unseen rows give an honest AUC and a p-value
	train_x, test_x, train_y, test_y=train_test_split(rows, labels, test_size=0.5, stratify=labels, random_state=SEED)
	model=RandomForestClassifier(random_state=SEED).fit(train_x, train_y)
	scores=model.predict_proba(test_x)[:, 1]
	auc=roc_auc_score(test_y, scores)
	p=stats.mannwhitneyu(scores[test_y==1], scores[test_y==0], alternative="greater").pvalue  # the same test that AUC is built on
	return auc, p, dict(zip(both.columns, model.feature_importances_))


def mmd_test(both, n_old, size=300, shuffles=1000):  # whole rows: real MMD vs MMD of random shuffles
	rows=both.to_numpy()
	rng=np.random.default_rng(SEED)
	size=min(size, n_old, len(rows)-n_old)
	old_rows=rows[rng.choice(n_old, size, replace=False)]
	new_rows=rows[n_old:][rng.choice(len(rows)-n_old, size, replace=False)]
	sample=np.vstack([old_rows, new_rows])
	dist=((sample[:, None, :]-sample[None, :, :])**2).sum(axis=2)  # squared distance between every pair of rows
	bandwidth=np.median(dist[dist>0]) if (dist>0).any() else 1.0   # median heuristic
	sim=np.exp(-dist/bandwidth)  # Gaussian (RBF) kernel

	def mmd(side):  # side: 1 for rows counted as "old", 0 for "new"
		a=side/size
		b=(1-side)/size
		return a@sim@a+b@sim@b-2*a@sim@b

	side=np.array([1.0]*size+[0.0]*size)
	observed=mmd(side)
	count=sum(mmd(rng.permutation(side))>=observed for _ in range(shuffles))
	return observed, (count+1)/(shuffles+1)


def read(data):  # a file name or a table that's already loaded
	return data.reset_index(drop=True) if isinstance(data, pd.DataFrame) else pd.read_csv(data)


def check_drift(old_file, new_file, correction="holm", alpha=ALPHA):  # the main function: runs every test, returns the results
	old_df=read(old_file)
	new_df=read(new_file)
	common=[c for c in old_df.columns if c in new_df.columns]
	old_df, new_df=old_df[common], new_df[common]

	table=column_tests(old_df, new_df)
	both=to_numbers(old_df, new_df)
	auc, auc_p, importance=classifier_test(both, len(old_df))
	mmd_value, mmd_p=mmd_test(both, len(old_df))

	# one correction over every test at once (all columns + the two whole-row tests),
	# so the chance of a false "Drift detected" on unchanged data stays at alpha
	fixed=adjust(list(table["p_value"])+[auc_p, mmd_p], correction)
	table["p_adjusted"]=fixed[:-2]
	table["changed"]=table["p_adjusted"]<alpha

	summary={
		"columns_changed": int(table["changed"].sum()),
		"columns_total": len(table),
		"classifier_auc": auc,
		"classifier_p": auc_p,
		"classifier_p_adjusted": fixed[-2],
		"classifier_changed": fixed[-2]<alpha,
		"mmd": mmd_value,
		"mmd_p": mmd_p,
		"mmd_p_adjusted": fixed[-1],
		"mmd_changed": fixed[-1]<alpha,
		"correction": correction,
		"alpha": alpha,
		"importance": importance,
	}
	summary["drift"]=bool(summary["columns_changed"]>0 or summary["classifier_changed"] or summary["mmd_changed"])
	return table, summary


if __name__=="__main__":  # quick demo on the example files
	table, summary=check_drift("reference.csv", "current.csv")
	print(table.round(4).to_string(index=False))
	print()
	print(summary["columns_changed"], "of", summary["columns_total"], "columns changed")
	print("Domain classifier AUC:", round(summary["classifier_auc"], 3), "| changed:", summary["classifier_changed"])
	print("MMD p-value:", round(summary["mmd_p"], 4), "| changed:", summary["mmd_changed"])
	print("Verdict:", "drift" if summary["drift"] else "no drift")
