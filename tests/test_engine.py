import numpy as np                                            # for making random test data
import pandas as pd                                           # for building test tables
from scipy import stats                                       # the reference versions we compare our numbers with
from driftcheck.engine import (psi, psi_size, number_groups, category_counts, column_tests, adjust,
                    to_numbers, classifier_test, mmd_test, check_drift)   # borrow every function we want to check


def make_data(shift):                                         # builds fake customers where we KNOW the right answer
	rng=np.random.default_rng(0)                              # random number maker with a fixed seed, so data is the same every time
	old=pd.DataFrame({                                        # 400 old customers
		"age": rng.normal(30, 5, 400),                        # ages around 30, give or take about 5
		"city": rng.choice(["Beirut", "Saida", "Tripoli"], 400),   # random cities
	})
	new=pd.DataFrame({                                        # 400 new customers
		"age": rng.normal(30+shift, 5, 400),                  # ages around 30 + shift (shift=0: same; shift=10: 10 years older)
		"city": rng.choice(["Beirut", "Saida", "Tripoli"], 400),   # cities drawn the same way, so city never changes
	})
	return old, new                                           # give back both tables


def test_psi_is_zero_when_nothing_changes():                  # identical tables must give PSI 0
	assert psi([[10, 20, 30], [10, 20, 30]])==0               # assert = "this must be true, otherwise the test fails"


def test_psi_is_big_when_everything_moves():                  # customers moving between groups must give a big PSI
	assert psi([[3, 2, 0], [2, 0, 3]])>0.2                    # over 0.2 = big change


def test_number_groups_counts_every_value():                  # every value must land in exactly one group
	old, new=make_data(0)                                     # data with no change
	table=number_groups(old["age"], new["age"])               # make the group counts for age
	assert sum(table[0])==400                                 # all 400 old ages counted
	assert sum(table[1])==400                                 # all 400 new ages counted
	assert len(table[0])==10                                  # exactly 10 groups


def test_category_counts_includes_categories_from_both_years():   # a category seen in only one year must still be counted
	table=category_counts(pd.Series(["a", "a", "b"]), pd.Series(["b", "c"]))   # "c" only appears in the new data
	assert table==[[2, 1, 0], [0, 1, 1]]                      # old: a=2, b=1, c=0 / new: a=0, b=1, c=1


def test_check_drift_finds_the_changed_column():             # only age changed, so only age should be flagged
	old, new=make_data(10)                                    # new customers are 10 years older
	table, summary=check_drift(old, new)                      # tables can go in directly, not only file names
	changed=table.set_index("column")["changed"]              # look up the "changed" result by column name
	assert changed["age"]                                     # age must be flagged
	assert not changed["city"]                                # city must NOT be flagged
	assert summary["drift"]                                   # and the overall verdict says drift


def test_check_drift_finds_nothing_when_nothing_changes():    # no change = no column flagged, no drift
	old, new=make_data(0)                                     # same kind of customers both years
	table, summary=check_drift(old, new)
	assert not table["changed"].any()                         # .any() is True if at least one is flagged; we want none
	assert not summary["drift"]


def test_classifier_detects_change_and_blames_age():          # the model should tell the years apart, mainly by age
	old, new=make_data(10)
	both=to_numbers(old, new)                                 # prepare the numbers
	auc, p, importance=classifier_test(both, len(old))        # run the classifier
	assert auc>0.6                                            # it can tell them apart
	assert p<0.05                                             # and that is not luck
	assert importance["age"]==max(importance.values())        # age is the column it relied on most


def test_classifier_cannot_tell_identical_data_apart():       # no change = the model can only guess
	old, new=make_data(0)
	auc, p, importance=classifier_test(to_numbers(old, new), len(old))
	assert 0.4<auc<0.6                                        # close to a coin flip, and not oddly below it
	assert p>0.05


def test_mmd_detects_change():                                # MMD should notice the age change
	old, new=make_data(10)
	value, p=mmd_test(to_numbers(old, new), len(old), size=100, shuffles=50)   # smaller settings so the test runs fast
	assert p<0.05                                             # the change is not luck


def test_mmd_quiet_when_nothing_changes():                    # no change = MMD stays quiet
	old, new=make_data(0)
	value, p=mmd_test(to_numbers(old, new), len(old), size=100, shuffles=50)
	assert p>0.05                                             # could easily be luck


def test_check_drift_on_files(tmp_path):                      # the whole engine, run on real files; tmp_path = a temporary folder pytest gives us
	old, new=make_data(10)
	old.to_csv(tmp_path/"old.csv", index=False)               # save the old customers as a CSV file
	new.to_csv(tmp_path/"new.csv", index=False)               # save the new customers as a CSV file
	table, summary=check_drift(tmp_path/"old.csv", tmp_path/"new.csv")   # run the boss function, like the window does
	assert summary["columns_total"]==2                        # two columns checked (age and city)
	assert summary["columns_changed"]==1                      # only one changed (age)
	assert summary["classifier_changed"]                      # the classifier noticed
	assert summary["mmd_changed"]                             # MMD noticed


def test_ks_matches_scipy():                                  # our KS p-value must be exactly scipy's
	old, new=make_data(1)
	table=column_tests(old, new).set_index("column")
	assert table.loc["age", "p_value"]==stats.ks_2samp(old["age"], new["age"]).pvalue


def test_chi_square_matches_scipy():                          # our chi-square p-value must be exactly scipy's
	old, new=make_data(0)
	table=column_tests(old, new).set_index("column")
	counts=category_counts(old["city"], new["city"])
	assert table.loc["city", "p_value"]==stats.chi2_contingency(counts).pvalue


def test_few_valued_number_column_uses_chi_square():          # a 1-5 rating is a category, not a smooth number
	old=pd.DataFrame({"rating": [1, 2, 3, 4, 5]*40})
	new=pd.DataFrame({"rating": [1, 2, 3, 4, 5]*40})
	assert column_tests(old, new)["test"][0]=="Chi2"


def test_mmd_matches_a_direct_calculation():                  # MMD worked out the slow, obvious way must give the same number
	rng=np.random.default_rng(1)
	both=pd.DataFrame(rng.normal(size=(40, 2)))
	value, p=mmd_test(both, 20, size=20, shuffles=10)
	x=both.to_numpy()
	d=((x[:, None, :]-x[None, :, :])**2).sum(axis=2)
	k=np.exp(-d/np.median(d[d>0]))                            # Gaussian kernel, median bandwidth
	direct=k[:20, :20].mean()+k[20:, 20:].mean()-2*k[:20, 20:].mean()
	assert abs(value-direct)<1e-9


def test_holm_and_bh_match_known_answers():                   # textbook example: p = 0.01, 0.04, 0.03, 0.005
	p=[0.01, 0.04, 0.03, 0.005]
	assert np.allclose(adjust(p, "holm"), [0.03, 0.06, 0.06, 0.02])
	assert np.allclose(adjust(p, "bh"), [0.02, 0.04, 0.04, 0.02])
	assert np.allclose(adjust(p, "none"), p)


def test_psi_size_words():                                    # the words shown in the window
	assert psi_size(0.05)=="small"
	assert psi_size(0.15)=="moderate"
	assert psi_size(0.5)=="large"


def test_false_alarm_rate_is_about_alpha():                   # on data that never changes, KS should cry wolf about 5% of the time
	rng=np.random.default_rng(7)
	alarms=0
	for i in range(300):
		old=pd.DataFrame({"x": rng.normal(size=200)})
		new=pd.DataFrame({"x": rng.normal(size=200)})
		alarms+=column_tests(old, new)["p_value"][0]<0.05
	assert 0.02<alarms/300<0.09                               # 5% give or take chance


def test_correction_stops_false_flags_with_many_columns():    # 20 unchanged columns: without correction some get flagged, with Holm none should
	rng=np.random.default_rng(3)
	old=pd.DataFrame(rng.normal(size=(300, 20)), columns=[f"c{i}" for i in range(20)])
	new=pd.DataFrame(rng.normal(size=(300, 20)), columns=[f"c{i}" for i in range(20)])
	table=column_tests(old, new)
	assert (adjust(table["p_value"], "holm")<0.05).sum()<=(table["p_value"]<0.05).sum()
	assert (adjust(table["p_value"], "holm")<0.05).sum()==0



def test_psi_chance_level_falls_with_more_rows():   # small files give big PSI values by luck alone; big files don't
	rng=np.random.default_rng(2)
	small=column_tests(pd.DataFrame({"x": rng.normal(size=100)}), pd.DataFrame({"x": rng.normal(size=100)}))
	big=column_tests(pd.DataFrame({"x": rng.normal(size=3000)}), pd.DataFrame({"x": rng.normal(size=3000)}))
	assert big["psi_chance"][0]<small["psi_chance"][0]
	assert big["psi"][0]<=big["psi_chance"][0]          # unchanged data stays within chance
	shifted=column_tests(pd.DataFrame({"x": rng.normal(size=3000)}), pd.DataFrame({"x": rng.normal(1, 1, 3000)}))
	assert shifted["psi"][0]>shifted["psi_chance"][0]     # a real shift goes well past it
