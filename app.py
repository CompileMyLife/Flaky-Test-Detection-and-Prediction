from pandas.core.indexing import need_slice
from scipy.sparse import rand
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from imblearn.over_sampling import RandomOverSampler
from imblearn.pipeline import Pipeline

from sklearn.model_selection import (
    StratifiedKFold,
    StratifiedGroupKFold
)

from sklearn.dummy import DummyClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from xgboost import XGBClassifier

from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    confusion_matrix,
    f1_score,
    matthews_corrcoef,
    precision_score,
    recall_score,
    PrecisionRecallDisplay
)

from pathlib import Path

ROOT = Path(__file__).resolve().parent
DATA_DIR = ROOT / "data"
RAW_DATA_DIR = DATA_DIR / "raw"
PROCESSED_DATA_DIR = DATA_DIR / "processed"
RESULTS_DIR = ROOT / "results"

DEBUG = True

kFolds = 10
randomSeed = 35

projectSummary = ()

def checkModel(
        y_test: pd.Series,
        predictions: np.ndarray,
        probabilities: np.ndarray
        ) -> dict:

    # force both labels so the confusion matrix always has four entries
    TN, FP, FN, TP = confusion_matrix(y_test, predictions, labels=[0, 1]).ravel()

    # AP evaluates positive class ranking
    avgPrecision = (
        average_precision_score(y_test, probabilities)
        if np.any(y_test == 1) else np.nan
        )

    falsePositiveRate = FP / (FP + TN) if FP + TN else np.nan

    # zero divsion=0 so that for any models that never predict flaky tests
    metrics = {
        'accuracy'  : accuracy_score(y_test, predictions),
        'precision' : precision_score(y_test, predictions, zero_division=0),
        'recall'    : recall_score(y_test, predictions, zero_division=0),
        'f1'        : f1_score(y_test, predictions, zero_division=0),
        'mcc'       : matthews_corrcoef(y_test, predictions),
        'TN'        : TN,
        'TP'        : TP,
        'FN'        : FN,
        'FP'        : FP,
        'ap'        : avgPrecision,
        'false_pos_rate' : falsePositiveRate
    }

    return metrics


def runExperiment(
        X: pd.DataFrame,
        y: pd.Series,
        groups: pd.Series,
        splits: list,
        modelName: str,
        balanceMethod: str,
        validationMethod: str
        ) -> tuple[list, np.ndarray, np.ndarray]:

    foldResults = []

    # store validation predictions at original row positions
    totalPredictions   = np.empty(len(y), dtype=int)
    totalProbabilities = np.empty(len(y), dtype=float)

    for kFold, (trainIdx, testIdx) in enumerate(splits, 1):
        X_train = X.iloc[trainIdx]
        y_train = y.iloc[trainIdx]

        X_test = X.iloc[testIdx]
        y_test = y.iloc[testIdx]

        assert y_train.nunique() == 2, \
            f"WARNING: Training Fold {kFold} does not have both classes"

        trainProjects = set(groups.iloc[trainIdx])
        testProjects = set(groups.iloc[testIdx])

        # no project can be present in both sets during grouped validation
        if validationMethod == 'grouped':
            assert trainProjects.isdisjoint(testProjects), \
                "WARNING: Project Data leakage"

        # create fresh pipeline per kth fold
        pipeline = createPipeline(modelName, balanceMethod, y_train)
        pipeline.fit(X_train, y_train)

        # check unchanged test data and class imbalance
        predictions = pipeline.predict(X_test)
        probabilities = pipeline.predict_proba(X_test)[:, 1]

        totalPredictions[testIdx] = predictions
        totalProbabilities[testIdx] = probabilities

        metrics = checkModel(y_test, predictions, probabilities)

        foldResult = {
            'validation'    : validationMethod,
            'model'         : modelName,
            'balance'       : balanceMethod,
            'fold'          : kFold,
            'test_n'        : len(testIdx),
            'test_flaky'    : int(y_test.sum()),
            'test_projects' : '|'.join(sorted(testProjects))
        }

        foldResult.update(metrics)

        foldResults.append(foldResult)

        if DEBUG:
            print(f"DEBUG: {validationMethod} | {modelName} | {balanceMethod} |"
                  f"Fold {kFold / len(splits)} | F1: {metrics['f1']:.4f} |"
                  f"AP: {metrics['ap']:.4f}", flush=True)

    print(f"INFO: Completed {validationMethod}: {modelName} / {balanceMethod}", flush=True)

    return foldResults, totalPredictions, totalProbabilities


def createPipeline(
        modelName: str,
        balanceMethod: str,
        trainTargets: pd.Series
        ) -> Pipeline:

    # increase the cost of minority class errors when class weighting is enabled
    weighted = 'weighted'
    balanceMethod = 'weighted'

    classWeight = 'balanced' if weighted else None

    if modelName == 'Dummy':
        # majority class baseline; does not learn feature relationships
        model = DummyClassifier(strategy='most_frequent')

    elif modelName == 'Logistic Regression':
        model = LogisticRegression(
            max_iter=2000,
            class_weight=classWeight,
            random_state=randomSeed
            )

    elif modelName == 'Paper Random Forest':
        model = RandomForestClassifier(
            n_estimators=250,
            criterion='entropy'
        )

    elif modelName == 'Random Forest':
        model = RandomForestClassifier(
            n_estimators=200,
            max_depth=12,
            n_jobs=2,
            random_state=randomSeed,
            class_weight=classWeight
        )

    elif modelName == 'XGBoost':
        # calculate the positive class weight from training labels
        negativeCount = (trainTargets == 0).sum()
        positiveCount = (trainTargets == 1).sum()

        positiveWeight = negativeCount / positiveCount if weighted else 1.0

        model = XGBClassifier(
            n_estimators=200,
            max_depth=4,
            learning_rate=0.1,
            eval_metric='logloss',
            scale_pos_weight=positiveWeight,
            random_state=randomSeed,
            n_jobs=2,
            tree_method='hist'
            )

    else:
        raise ValueError(f"Unknown Model: {modelName}")

    # fit the imputer on training data
    pipelineSteps = [
        ('impute', SimpleImputer(strategy='median'))
    ]

    # logistic regression needs comparable feature scales whereas trees don't
    if modelName == 'Logistic Regression':
        pipelineSteps.append(
            ('scale', StandardScaler())
        )

    #duplicate minority class samples during training
    # unlike SMOTE, random oversampling preserves binary features
    if balanceMethod == 'oversampling':
        pipelineSteps.append(
            ('oversample', RandomOverSampler(random_state=randomSeed))
        )

    pipelineSteps.append(
        ('model', model)
    )

    return Pipeline(pipelineSteps)


def crossValidationSplits(
        X: pd.DataFrame,
        y: pd.Series,
        groups: pd.Series
        ) -> tuple[list, list]:

    # k fold validation with equal distribution of targets or best it can
    skf = StratifiedKFold(
        n_splits=kFolds,
        shuffle=True,
        random_state=randomSeed
        )

    # grouped k fold validation
    sgkf = StratifiedGroupKFold(
        n_splits=kFolds,
        shuffle=True,
        random_state=randomSeed
        )

    stratifiedSplits = list(skf.split(X, y))
    groupedSplits    = list(sgkf.split(X, y, groups))

    if DEBUG:
        print('-' * 80)
        print(f"DEBUG: Stratified splits:\n{stratifiedSplits}")
        print('-' * 80)
        print(f"DEBUG: Grouped splits:\n{groupedSplits}")

    return stratifiedSplits, groupedSplits


def preprocessData(
        features: pd.DataFrame,
        data: pd.DataFrame
        ) -> tuple[pd.DataFrame, pd.Series, pd.Series]:

    # allFeatures column has all features not categorized; drop NaN aswell
    featureNames = features['allFeatures'].dropna().unique().tolist()

    matchingFeatures = [
        column for column in featureNames
        if column in data.columns
    ]

    missingFeatures = set(featureNames) - set(data.columns)

    assert isinstance(missingFeatures, set) and not len(missingFeatures) > 0, \
        f"WARNING: Missing Features: {missingFeatures}"

    print('-' * 80)
    print(f"INFO: Matching Features: {matchingFeatures}")

    X = data[matchingFeatures].copy()

    labels = data['flaky'].astype(int)

    groups = data['project'].copy()

    if DEBUG:
        print('-' * 80)
        print(f"DEBUG: Data X:\n{X}")
        print('-' * 80)
        print(f"DEBUG: Labels:\n{labels}")
        print('-' * 80)
        print(f"DEBUG: Groups:\n{groups}")

    return X, labels, groups


def plotDistribution(df: pd.DataFrame) -> None:
    print('-' * 80)
    print(f"INFO: Flaky Values Count:\n{df['flaky'].value_counts()}")
    print('-' * 80)
    print(f"INFO: Flaky Normalized Distribution:\n{df['flaky'].value_counts(normalize=True) * 100}")

    df['flaky'].value_counts().sort_index().plot(kind='bar')

    plt.title('Distribution of Flaky and Non-Flaky Tests')
    plt.xlabel('Test Classification')
    plt.ylabel('Number of Tests')
    plt.xticks([0,1], ['Non-Flaky', 'Flaky'], rotation=0)
    plt.show()



def plotComparison(summary: pd.DataFrame) -> None:
    for metric in ['f1', 'ap']:
        # Experiment 2: compare all balancing methods under stratified CV
        imbalanceResults = summary[
            (summary['validation'] == 'stratified') & (summary['model'] != 'Dummy')
        ]

        imbalanceResults.pivot(
            index='model', columns='balance', values=metric
        ).plot.bar(rot=15)

        plt.ylabel(metric.upper())
        plt.ylim(0, 1)
        plt.tight_layout()

        plt.savefig(RESULTS_DIR / f'imbalance_{metric}.png', dpi=160)
        plt.close()

def plotPrecisionRecall(
        y: pd.Series,
        totalPredictions: dict,
        modelNames: list[str]
        ) -> None:

    fig, ax = plt.subplots()

    # Experiment 1: compare unbalanced models using pooled validation scores
    for modelName in modelNames:
        _, probabilities = totalPredictions[('stratified', modelName, 'none')]

        PrecisionRecallDisplay.from_predictions(y, probabilities, name=modelName, ax=ax)

        # positive class prevalence provides a refernce for avg precision
        ax.axhline(y.mean(), linestyle='--', color='gray', label='Positive Prevalence')

        ax.legend()
        ax.set_title('Pooled out of fold precision recall curves')
        fig.tight_layout()

        fig.savefig(RESULTS_DIR / 'precision_recall.png', dpi=160)
        plt.close(fig)


def summarizeResults(
        foldResults: list,
        totalPredictions: dict,
        y_test: pd.Series
        ) -> pd.DataFrame:

    # save each validation fold and confusion matrix counts
    folds = pd.DataFrame(foldResults)
    folds.to_csv(RESULTS_DIR / 'fold_metrics.csv', index=False)

    groupingCols = ['validation', 'model', 'balance']
    metricCols   = ['accuracy', 'precision', 'recall', 'f1', 'ap', 'mcc', 'false_pos_rate']

    summary = (
        folds.groupby(groupingCols, sort=False)[metricCols].mean().reset_index()
    )

    variability = (
        folds.groupby(groupingCols, sort=False)[
                [
                    'f1',
                    'ap'
                ]
            ].std().reset_index().rename(
                columns={
                    'f1': 'f1_std',
                    'ap': 'ap_std'
                    }
                )
    )

    summary = summary.merge(variability, on=groupingCols)
    summary.to_csv(RESULTS_DIR / 'summary_metrics.csv', index=False)


    # pooled metrics combined predictions for all testcases
    pooledResults = []

    for config, (predictions, probabilities) in totalPredictions.items():
        validationMethod, modelName, balanceMethod = config

        pooledResult = {
            'validation' : validationMethod,
            'model'      : modelName,
            'balance'    : balanceMethod
        }

        pooledResult.update(checkModel(y_test, predictions, probabilities))
        pooledResults.append(pooledResult)

    pd.DataFrame(pooledResults).to_csv(RESULTS_DIR / 'pooled_metrics.csv', index=False)

    print(f"INFO: Summary Results:\n{summary.round(4).to_string(index=False)}")

    return summary


def summarizeData(df: pd.DataFrame) -> None:

    plotDistribution(df)

    # group by project and apply (count, sum and mean) for flaky column
    projectSummary = (
            df.groupby('project')['flaky'].agg(['count', 'sum', 'mean'])
            )

    # relabel columns
    projectSummary.columns = [
            'total_tests',
            'flaky_tests',
            'flaky_ratio'
            ]

    projectSummary['flaky_in_pct'] = (
            projectSummary['flaky_ratio'] * 100
            )

    # sort by flaky_in_pct column
    projectSummary = projectSummary.sort_values(
            'flaky_in_pct', ascending=False
            )

    print('-' * 80)
    print(f"INFO: Data Summary:\n{projectSummary}")


def loadData(input_file: Path) -> pd.DataFrame:
    df = pd.read_csv(input_file)

    if DEBUG:
        print('-' * 80)
        print(f"DEBUG: Dataset: {input_file}")
        print('-' * 80)
        print(f"DEBUG: Dataset Shape: \n{df.shape}")

    return df


def main() -> None:
    # Check if dataset dir exists else create directory
    DATA_DIR.mkdir(exist_ok=True)
    RAW_DATA_DIR.mkdir(exist_ok=True)
    PROCESSED_DATA_DIR.mkdir(exist_ok=True)

    data = loadData(RAW_DATA_DIR / "processed_data.csv")
    featureDefinitions = loadData(RAW_DATA_DIR / "FlakeFlaggerFeaturesTypes.csv")

    summarizeData(data)

    X, y, projects = preprocessData(featureDefinitions, data)

    stratifiedSplits, groupedSplits = crossValidationSplits(X, y, projects)

    models = [
        'Logistic Regression',
        'Paper Random Forest',
        'Random Forest',
        'XGBoost'
    ]

    balanceMethods = [
        'none',
        'weighted',
        'oversampling'
    ]

    # (validation method, model name, balancing method)
    configs = [
        ('stratified', 'Dummy', 'none')
    ]

    # Experiment 1 and 2
    for modelName in models:
        for balanceMethod in balanceMethods:
            configs.append(
                ('stratified', modelName, balanceMethod)
            )

    # Experiment 3
    for modelName in models:
        configs.append(
            ('grouped', modelName, 'none')
        )

    foldResults = []
    totalPredictions = {}

    for validationMethod, modelName, balanceMethod in configs:
        splits = stratifiedSplits if validationMethod == 'stratified' else groupedSplits

        results, predictions, probabilities = runExperiment(
            X,
            y,
            projects,
            splits,
            modelName,
            balanceMethod,
            validationMethod
            )

        foldResults.extend(results)

        config = (validationMethod, modelName, balanceMethod)
        totalPredictions[config] = (predictions, probabilities)

    # save metrics and plot data
    summary = summarizeResults(foldResults, totalPredictions, y)

    plotComparison(summary)
    plotPrecisionRecall(y, totalPredictions, models)


if __name__ == "__main__":
    main()
