from driftcheck import check_drift

table, summary = check_drift('wine_reference.csv', 'wine_current.csv')
print(table.round(4).to_string(index=False))
print('Classifier AUC:', round(summary['classifier_auc'], 3))
print('MMD p-value:', round(summary['mmd_p'], 4))
