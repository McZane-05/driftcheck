import numpy as np                                            # for making random test data
import pandas as pd                                           # for building test tables
from driftcheck.engine import (psi, number_groups, category_counts, column_tests,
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


def test_column_tests_finds_the_changed_column():             # only age changed, so only age should be flagged
	old, new=make_data(10)                                    # new customers are 10 years older
	table=column_tests(old, new)                              # run the per-column tests
	changed=table.set_index("column")["changed"]              # look up the "changed" result by column name
	assert changed["age"]                                     # age must be flagged
	assert not changed["city"]                                # city must NOT be flagged


def test_column_tests_finds_nothing_when_nothing_changes():   # no change = no column flagged
	old, new=make_data(0)                                     # same kind of customers both years
	table=column_tests(old, new)
	assert not table["changed"].any()                         # .any() is True if at least one is flagged; we want none


def test_classifier_detects_change_and_blames_age():          # the model should tell the years apart, mainly by age
	old, new=make_data(10)
	both=to_numbers(old, new)                                 # prepare the numbers
	auc, importance=classifier_test(both, len(old))           # run the classifier
	assert auc>0.6                                            # it can tell them apart
	assert importance["age"]==max(importance.values())        # age is the column it relied on most


def test_classifier_cannot_tell_identical_data_apart():       # no change = the model can only guess
	old, new=make_data(0)
	auc, importance=classifier_test(to_numbers(old, new), len(old))
	assert auc<0.6                                            # close to a coin flip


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
