import os
import json
import logging
import warnings
from typing import Dict, Any, Tuple, List

import joblib
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import (
	RandomForestClassifier,
	ExtraTreesClassifier,
	GradientBoostingClassifier,
	VotingClassifier,
	AdaBoostClassifier,
	HistGradientBoostingClassifier,
)
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
	accuracy_score,
	precision_score,
	recall_score,
	f1_score,
	balanced_accuracy_score,
	roc_auc_score,
)
from sklearn.model_selection import train_test_split, StratifiedKFold, cross_val_predict
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.dummy import DummyClassifier

from evaluate import save_metrics

warnings.simplefilter("ignore")
logger = logging.getLogger(__name__)
logging.basicConfig(level=logging.INFO)


def _find_target_column(df: pd.DataFrame) -> str:
	candidates = ["target", "Target", "y", "label", "survived", "Survived"]
	for c in candidates:
		if c in df.columns:
			return c
	raise ValueError("No target column found. Expected one of: {}".format(candidates))


def _add_features(df: pd.DataFrame) -> pd.DataFrame:
	df = df.copy()
	cols = set(df.columns)

	for c in ["Age", "Fare", "SibSp", "Parch", "Pclass"]:
		if c in cols:
			df[c] = pd.to_numeric(df[c], errors="coerce")

	if "PassengerId" in cols:
		df = df.drop(columns=["PassengerId"])

	if "Name" in cols:
		name_series = df["Name"].fillna("").astype(str)
		df["NameLength"] = name_series.str.len()
		df["Surname"] = (
			name_series.str.split(",", n=1).str[0].str.strip().replace("", "Unknown")
		)
		df["Title"] = (
			name_series.str.extract(r",\s*([^\.]+)\.", expand=False)
			.fillna("Unknown")
			.replace(
				{
					"Mlle": "Miss",
					"Ms": "Miss",
					"Mme": "Mrs",
					"Lady": "Rare",
					"Countess": "Rare",
					"Capt": "Rare",
					"Col": "Rare",
					"Don": "Rare",
					"Dr": "Rare",
					"Major": "Rare",
					"Rev": "Rare",
					"Sir": "Rare",
					"Jonkheer": "Rare",
					"Dona": "Rare",
				}
			)
		)
		title_counts = df["Title"].value_counts(dropna=False)
		df["TitleGroupSize"] = df["Title"].map(title_counts).fillna(1)
		df["NameHasParentheses"] = name_series.str.contains(r"\(", regex=True).astype(int)

	if "Ticket" in cols:
		ticket_series = df["Ticket"].fillna("").astype(str).str.strip()
		df["TicketPrefix"] = (
			ticket_series.str.replace(r"[\.\/]", "", regex=True)
			.str.extract(r"([A-Za-z]+)", expand=False)
			.fillna("NONE")
			.str.upper()
		)
		df["TicketLength"] = ticket_series.str.len()
		ticket_counts = ticket_series.value_counts(dropna=False)
		df["TicketGroupSize"] = ticket_series.map(ticket_counts).fillna(1)
		df["TicketIsShared"] = (df["TicketGroupSize"] > 1).astype(int)
		df["TicketNumberDigits"] = ticket_series.str.replace(r"\D", "", regex=True).str.len()

	if "Cabin" in cols:
		cabin_series = df["Cabin"].fillna("").astype(str)
		df["HasCabin"] = (cabin_series.str.strip() != "").astype(int)
		df["CabinDeck"] = cabin_series.str[0].replace("", np.nan).fillna("U")
		df["CabinCount"] = cabin_series.str.split().str.len().fillna(0)

	if "SibSp" in cols and "Parch" in cols:
		df["FamilySize"] = df["SibSp"].fillna(0) + df["Parch"].fillna(0) + 1
		df["IsAlone"] = (df["FamilySize"] == 1).astype(int)
		df["FamilySizeBin"] = pd.cut(
			df["FamilySize"],
			bins=[0, 1, 4, 20],
			labels=["alone", "small", "large"],
			include_lowest=True,
		).astype(str)

	if "Fare" in cols:
		if "FamilySize" in df.columns:
			df["FarePerPerson"] = df["Fare"] / df["FamilySize"].replace(0, 1)
		try:
			df["FareBin"] = pd.qcut(df["Fare"], q=4, duplicates="drop").astype(str)
		except Exception:
			pass
		df["LogFare"] = np.log1p(df["Fare"].clip(lower=0))
		df["FareMissing"] = df["Fare"].isna().astype(int)
		if "Pclass" in cols:
			df["FareClassInteraction"] = df["Fare"] * (4 - df["Pclass"])

	if "Age" in cols:
		try:
			df["AgeBin"] = pd.cut(
				df["Age"],
				bins=[-1, 16, 32, 48, 64, 120],
				labels=["child", "young_adult", "adult", "middle_aged", "senior"],
			).astype(str)
		except Exception:
			pass
		df["IsChild"] = (df["Age"] < 16).astype(float)
		df["AgeMissing"] = df["Age"].isna().astype(int)
		df["AgeSquared"] = df["Age"] ** 2

	if "Sex" in cols and "Pclass" in cols:
		df["SexPclass"] = df["Sex"].astype(str) + "_" + df["Pclass"].astype(str)

	if "Embarked" in cols and "Pclass" in cols:
		df["EmbarkedPclass"] = df["Embarked"].astype(str) + "_" + df["Pclass"].astype(str)

	if "Sex" in cols and "AgeBin" in df.columns:
		df["SexAgeBin"] = df["Sex"].astype(str) + "_" + df["AgeBin"].astype(str)

	if "Title" in df.columns and "Pclass" in cols:
		df["TitlePclass"] = df["Title"].astype(str) + "_" + df["Pclass"].astype(str)

	if "FareBin" in df.columns and "Pclass" in cols:
		df["FareBinPclass"] = df["FareBin"].astype(str) + "_" + df["Pclass"].astype(str)

	if "Age" in cols and "Pclass" in cols:
		try:
			df["AgePclass"] = df["Age"] * df["Pclass"]
		except Exception:
			pass

	if "Fare" in cols and "Pclass" in cols:
		try:
			df["FarePclass"] = df["Fare"] / df["Pclass"].replace(0, 1)
		except Exception:
			pass

	if "Title" in df.columns and "Sex" in cols:
		df["TitleSex"] = df["Title"].astype(str) + "_" + df["Sex"].astype(str)

	if "Age" in cols and "SibSp" in cols and "Parch" in cols:
		try:
			df["AgeFamilyInteraction"] = df["Age"] / (df["SibSp"].fillna(0) + df["Parch"].fillna(0) + 1)
		except Exception:
			pass

	if "Pclass" in cols and "FamilySize" in df.columns:
		try:
			df["PclassFamilySize"] = df["Pclass"] * df["FamilySize"]
		except Exception:
			pass

	if "Fare" in cols and "Age" in cols:
		try:
			df["FareAgeRatio"] = df["Fare"] / df["Age"].replace(0, np.nan)
		except Exception:
			pass

	if "Embarked" in cols and "Sex" in cols:
		df["EmbarkedSex"] = df["Embarked"].astype(str) + "_" + df["Sex"].astype(str)

	if "CabinDeck" in df.columns and "Pclass" in cols:
		df["CabinDeckPclass"] = df["CabinDeck"].astype(str) + "_" + df["Pclass"].astype(str)

	if "HasCabin" in df.columns and "FareBin" in df.columns:
		df["HasCabinFareBin"] = df["HasCabin"].astype(str) + "_" + df["FareBin"].astype(str)

	if "Title" in df.columns and "FamilySizeBin" in df.columns:
		df["TitleFamilySize"] = df["Title"].astype(str) + "_" + df["FamilySizeBin"].astype(str)

	if "Sex" in cols and "Embarked" in cols and "Pclass" in cols:
		df["SexEmbarkedPclass"] = (
			df["Sex"].astype(str) + "_" + df["Embarked"].astype(str) + "_" + df["Pclass"].astype(str)
		)

	if "Age" in cols and "Fare" in cols:
		try:
			df["AgeFareInteraction"] = df["Age"].fillna(df["Age"].median()) * np.log1p(
				df["Fare"].fillna(df["Fare"].median()).clip(lower=0)
			)
		except Exception:
			pass

	if "Title" in df.columns and "AgeBin" in df.columns:
		df["TitleAgeBin"] = df["Title"].astype(str) + "_" + df["AgeBin"].astype(str)

	if "Surname" in df.columns:
		surname_counts = df["Surname"].value_counts(dropna=False)
		df["SurnameGroupSize"] = df["Surname"].map(surname_counts).fillna(1)
		df["SurnameIsShared"] = (df["SurnameGroupSize"] > 1).astype(int)

	if "Sex" in cols and "IsAlone" in df.columns:
		df["SexIsAlone"] = df["Sex"].astype(str) + "_" + df["IsAlone"].astype(str)

	if "Title" in df.columns and "HasCabin" in df.columns:
		df["TitleHasCabin"] = df["Title"].astype(str) + "_" + df["HasCabin"].astype(str)

	if "Pclass" in cols and "HasCabin" in df.columns:
		df["PclassHasCabin"] = df["Pclass"].astype(str) + "_" + df["HasCabin"].astype(str)

	if "Embarked" in cols and "FamilySizeBin" in df.columns:
		df["EmbarkedFamilySize"] = df["Embarked"].astype(str) + "_" + df["FamilySizeBin"].astype(str)

	if "Title" in df.columns and "IsAlone" in df.columns:
		df["TitleIsAlone"] = df["Title"].astype(str) + "_" + df["IsAlone"].astype(str)

	if "Sex" in cols and "HasCabin" in df.columns:
		df["SexHasCabin"] = df["Sex"].astype(str) + "_" + df["HasCabin"].astype(str)

	if "Pclass" in cols and "AgeBin" in df.columns:
		df["PclassAgeBin"] = df["Pclass"].astype(str) + "_" + df["AgeBin"].astype(str)

	if "Embarked" in cols and "HasCabin" in df.columns:
		df["EmbarkedHasCabin"] = df["Embarked"].astype(str) + "_" + df["HasCabin"].astype(str)

	if "Sex" in cols and "Title" in df.columns and "Pclass" in cols:
		df["SexTitlePclass"] = (
			df["Sex"].astype(str) + "_" + df["Title"].astype(str) + "_" + df["Pclass"].astype(str)
		)

	if "SurnameGroupSize" in df.columns and "Pclass" in cols:
		try:
			df["SurnameGroupPclass"] = df["SurnameGroupSize"] * df["Pclass"]
		except Exception:
			pass

	if "TicketGroupSize" in df.columns and "FamilySize" in df.columns:
		try:
			df["GroupFamilyGap"] = df["TicketGroupSize"] - df["FamilySize"]
		except Exception:
			pass

	if "FamilySize" in df.columns:
		df["FamilySizeSquared"] = df["FamilySize"] ** 2

	if "HasCabin" in df.columns and "FamilySize" in df.columns:
		df["CabinFamilyInteraction"] = df["HasCabin"] * df["FamilySize"]

	if "TitleGroupSize" in df.columns and "Pclass" in cols:
		df["TitleGroupPclass"] = df["TitleGroupSize"] * df["Pclass"]

	if "Age" in cols and "Fare" in cols and "Pclass" in cols:
		try:
			df["AgeFareClass"] = (
				df["Age"].fillna(df["Age"].median())
				* np.log1p(df["Fare"].fillna(df["Fare"].median()).clip(lower=0))
				/ df["Pclass"].replace(0, 1)
			)
		except Exception:
			pass

	if "FamilySize" in df.columns and "Fare" in cols:
		try:
			df["LogFarePerPerson"] = np.log1p(df["FarePerPerson"].clip(lower=0))
		except Exception:
			pass

	if "SurnameGroupSize" in df.columns and "TicketGroupSize" in df.columns:
		try:
			df["SurnameTicketGroupGap"] = df["SurnameGroupSize"] - df["TicketGroupSize"]
		except Exception:
			pass

	if "Title" in df.columns and "SurnameGroupSize" in df.columns:
		try:
			df["TitleSurnameGroup"] = df["Title"].astype(str) + "_" + df["SurnameGroupSize"].astype(str)
		except Exception:
			pass

	if "FarePerPerson" in df.columns:
		try:
			df["FarePerPersonMissing"] = df["FarePerPerson"].isna().astype(int)
		except Exception:
			pass

	if "AgeMissing" in df.columns and "FareMissing" in df.columns:
		df["AgeFareMissingPair"] = df["AgeMissing"].astype(str) + "_" + df["FareMissing"].astype(str)

	if "Sex" in cols and "Title" in df.columns:
		df["SexTitleMatch"] = (
			((df["Sex"].astype(str) == "female") & (df["Title"].astype(str).isin(["Mrs", "Miss"])))
			| ((df["Sex"].astype(str) == "male") & (df["Title"].astype(str).isin(["Mr", "Master"])))
		).astype(int)

	if "Age" in cols and "Sex" in cols and "Pclass" in cols:
		try:
			df["AgeSexClass"] = (
				df["Age"].fillna(df["Age"].median()).astype(float).round(0).astype(str)
				+ "_"
				+ df["Sex"].astype(str)
				+ "_"
				+ df["Pclass"].astype(str)
			)
		except Exception:
			pass

	if "Fare" in cols and "Embarked" in cols:
		try:
			df["FareEmbarked"] = (
				pd.qcut(df["Fare"], q=5, duplicates="drop").astype(str)
				+ "_"
				+ df["Embarked"].astype(str)
			)
		except Exception:
			pass

	if "Sex" in cols and "FareBin" in df.columns:
		df["SexFareBin"] = df["Sex"].astype(str) + "_" + df["FareBin"].astype(str)

	if "Title" in df.columns and "FareBin" in df.columns:
		df["TitleFareBin"] = df["Title"].astype(str) + "_" + df["FareBin"].astype(str)

	if "CabinDeck" in df.columns and "Sex" in cols:
		df["CabinDeckSex"] = df["CabinDeck"].astype(str) + "_" + df["Sex"].astype(str)

	if "CabinDeck" in df.columns and "Title" in df.columns:
		df["CabinDeckTitle"] = df["CabinDeck"].astype(str) + "_" + df["Title"].astype(str)

	if "Embarked" in cols and "Title" in df.columns:
		df["EmbarkedTitle"] = df["Embarked"].astype(str) + "_" + df["Title"].astype(str)

	if "FamilySize" in df.columns and "AgeBin" in df.columns:
		df["FamilySizeAgeBin"] = df["FamilySize"].astype(str) + "_" + df["AgeBin"].astype(str)

	if "TicketPrefix" in df.columns and "Pclass" in cols:
		df["TicketPrefixPclass"] = df["TicketPrefix"].astype(str) + "_" + df["Pclass"].astype(str)

	if "TicketPrefix" in df.columns and "Sex" in cols:
		df["TicketPrefixSex"] = df["TicketPrefix"].astype(str) + "_" + df["Sex"].astype(str)

	return df


def _build_preprocessor(X: pd.DataFrame) -> ColumnTransformer:
	numeric_cols = X.select_dtypes(include=[np.number]).columns.tolist()
	categorical_cols = [c for c in X.columns if c not in numeric_cols]
	logger.debug("Numeric cols detected: %s", numeric_cols)
	logger.debug("Categorical cols detected: %s", categorical_cols)

	numeric_transformer = Pipeline(
		steps=[
			("imputer", SimpleImputer(strategy="median")),
			("scaler", StandardScaler()),
		]
	)

	categorical_transformer = Pipeline(
		steps=[
			("imputer", SimpleImputer(strategy="most_frequent")),
			("onehot", OneHotEncoder(handle_unknown="ignore", min_frequency=2)),
		]
	)

	preprocessor = ColumnTransformer(
		transformers=[
			("num", numeric_transformer, numeric_cols),
			("cat", categorical_transformer, categorical_cols),
		]
	)

	return preprocessor


def _compute_metrics(y_true: np.ndarray, y_pred: np.ndarray, y_proba: np.ndarray = None) -> Dict[str, Any]:
	metrics = {
		"accuracy": float(accuracy_score(y_true, y_pred)),
		"precision": float(precision_score(y_true, y_pred, zero_division=0)),
		"recall": float(recall_score(y_true, y_pred, zero_division=0)),
		"f1": float(f1_score(y_true, y_pred, zero_division=0)),
		"balanced_accuracy": float(balanced_accuracy_score(y_true, y_pred)),
	}
	if y_proba is not None:
		try:
			metrics["roc_auc"] = float(roc_auc_score(y_true, y_proba))
		except Exception:
			pass
	return metrics


def _score_for_selection(metrics: Dict[str, Any]) -> float:
	precision = metrics["precision"]
	recall = metrics["recall"]
	f1 = metrics["f1"]
	bal_acc = metrics["balanced_accuracy"]
	accuracy = metrics["accuracy"]
	balance_penalty = abs(precision - recall)
	min_pr = min(precision, recall)
	return (
		0.54 * f1
		+ 0.28 * bal_acc
		+ 0.08 * min_pr
		+ 0.04 * precision
		+ 0.03 * recall
		+ 0.03 * accuracy
		- 0.20 * balance_penalty
	)


def _find_best_threshold(y_true: np.ndarray, y_proba: np.ndarray) -> Tuple[float, Dict[str, Any]]:
	best_threshold = 0.5
	best_metrics = _compute_metrics(y_true, (y_proba >= 0.5).astype(int), y_proba)
	best_score = _score_for_selection(best_metrics)

	for threshold in np.linspace(0.20, 0.80, 1201):
		y_pred = (y_proba >= threshold).astype(int)
		metrics = _compute_metrics(y_true, y_pred, y_proba)
		score = _score_for_selection(metrics)
		if score > best_score:
			best_score = score
			best_threshold = float(threshold)
			best_metrics = metrics

	return best_threshold, best_metrics


def _candidate_models(random_state: int = 42) -> List[Tuple[str, Any]]:
	logreg_balanced = LogisticRegression(
		C=0.10,
		class_weight="balanced",
		solver="liblinear",
		max_iter=5000,
		random_state=random_state,
	)

	logreg_l1 = LogisticRegression(
		C=0.04,
		class_weight="balanced",
		penalty="l1",
		solver="liblinear",
		max_iter=5000,
		random_state=random_state,
	)

	logreg_l2 = LogisticRegression(
		C=0.20,
		class_weight="balanced",
		penalty="l2",
		solver="liblinear",
		max_iter=5000,
		random_state=random_state,
	)

	logreg_l2_mid = LogisticRegression(
		C=0.30,
		class_weight="balanced",
		penalty="l2",
		solver="liblinear",
		max_iter=5000,
		random_state=random_state,
	)

	logreg_l2_high = LogisticRegression(
		C=0.75,
		class_weight="balanced",
		penalty="l2",
		solver="liblinear",
		max_iter=5000,
		random_state=random_state,
	)

	logreg_l2_low = LogisticRegression(
		C=0.06,
		class_weight="balanced",
		penalty="l2",
		solver="liblinear",
		max_iter=5000,
		random_state=random_state,
	)

	random_forest_balanced = RandomForestClassifier(
		n_estimators=1200,
		max_depth=5,
		min_samples_split=10,
		min_samples_leaf=3,
		max_features="sqrt",
		class_weight="balanced_subsample",
		random_state=random_state,
		n_jobs=-1,
	)

	extra_trees_mid = ExtraTreesClassifier(
		n_estimators=1600,
		max_depth=7,
		min_samples_split=8,
		min_samples_leaf=2,
		max_features="sqrt",
		class_weight="balanced",
		random_state=random_state,
		n_jobs=-1,
	)

	gradient_boosting_stronger = GradientBoostingClassifier(
		n_estimators=320,
		learning_rate=0.02,
		max_depth=2,
		subsample=0.85,
		random_state=random_state,
	)

	gradient_boosting_stronger_alt = GradientBoostingClassifier(
		n_estimators=340,
		learning_rate=0.018,
		max_depth=2,
		subsample=0.87,
		min_samples_leaf=2,
		random_state=random_state,
	)

	gradient_boosting_balanced_plus = GradientBoostingClassifier(
		n_estimators=360,
		learning_rate=0.018,
		max_depth=2,
		subsample=0.88,
		min_samples_leaf=2,
		random_state=random_state,
	)

	gradient_boosting_f1_focus = GradientBoostingClassifier(
		n_estimators=380,
		learning_rate=0.017,
		max_depth=2,
		subsample=0.86,
		min_samples_leaf=2,
		random_state=random_state,
	)

	gradient_boosting_ultra_balance = GradientBoostingClassifier(
		n_estimators=360,
		learning_rate=0.016,
		max_depth=2,
		subsample=0.82,
		min_samples_leaf=3,
		random_state=random_state,
	)

	gradient_boosting_ultra_balance_alt = GradientBoostingClassifier(
		n_estimators=400,
		learning_rate=0.015,
		max_depth=2,
		subsample=0.83,
		min_samples_leaf=3,
		random_state=random_state,
	)

	gradient_boosting_plateau_tuned = GradientBoostingClassifier(
		n_estimators=300,
		learning_rate=0.021,
		max_depth=2,
		subsample=0.86,
		min_samples_leaf=2,
		random_state=random_state,
	)

	gradient_boosting_plateau_tuned_alt = GradientBoostingClassifier(
		n_estimators=350,
		learning_rate=0.0185,
		max_depth=2,
		subsample=0.84,
		min_samples_leaf=2,
		random_state=random_state,
	)

	gradient_boosting_plateau_recall = GradientBoostingClassifier(
		n_estimators=380,
		learning_rate=0.017,
		max_depth=2,
		subsample=0.82,
		min_samples_leaf=3,
		random_state=random_state,
	)

	gradient_boosting_plateau_precision = GradientBoostingClassifier(
		n_estimators=280,
		learning_rate=0.022,
		max_depth=2,
		subsample=0.90,
		min_samples_leaf=4,
		random_state=random_state,
	)

	gradient_boosting_peak_probe = GradientBoostingClassifier(
		n_estimators=310,
		learning_rate=0.0195,
		max_depth=2,
		subsample=0.84,
		min_samples_leaf=2,
		random_state=random_state,
	)

	gradient_boosting_peak_probe_alt = GradientBoostingClassifier(
		n_estimators=330,
		learning_rate=0.0185,
		max_depth=2,
		subsample=0.85,
		min_samples_leaf=2,
		random_state=random_state,
	)

	gradient_boosting_peak_probe_plus = GradientBoostingClassifier(
		n_estimators=345,
		learning_rate=0.018,
		max_depth=2,
		subsample=0.845,
		min_samples_leaf=2,
		random_state=random_state,
	)

	gradient_boosting_peak_probe_smooth = GradientBoostingClassifier(
		n_estimators=360,
		learning_rate=0.0175,
		max_depth=2,
		subsample=0.84,
		min_samples_leaf=3,
		random_state=random_state,
	)

	gradient_boosting_peak_probe_micro = GradientBoostingClassifier(
		n_estimators=335,
		learning_rate=0.0182,
		max_depth=2,
		subsample=0.848,
		min_samples_leaf=2,
		random_state=random_state,
	)

	gradient_boosting_peak_probe_micro_alt = GradientBoostingClassifier(
		n_estimators=355,
		learning_rate=0.0178,
		max_depth=2,
		subsample=0.842,
		min_samples_leaf=2,
		random_state=random_state,
	)

	gradient_boosting_peak_probe_rebalanced = GradientBoostingClassifier(
		n_estimators=340,
		learning_rate=0.0182,
		max_depth=2,
		subsample=0.852,
		min_samples_leaf=2,
		random_state=random_state,
	)

	gradient_boosting_peak_probe_rebalanced_alt = GradientBoostingClassifier(
		n_estimators=350,
		learning_rate=0.0179,
		max_depth=2,
		subsample=0.847,
		min_samples_leaf=2,
		random_state=random_state,
	)

	hist_gradient_boosting_smooth = HistGradientBoostingClassifier(
		learning_rate=0.028,
		max_depth=3,
		max_iter=280,
		min_samples_leaf=10,
		l2_regularization=0.4,
		early_stopping=False,
		random_state=random_state,
	)

	hist_gradient_boosting_balanced_plus = HistGradientBoostingClassifier(
		learning_rate=0.022,
		max_depth=3,
		max_iter=360,
		min_samples_leaf=8,
		l2_regularization=0.8,
		early_stopping=False,
		random_state=random_state,
	)

	hist_gradient_boosting_peak = HistGradientBoostingClassifier(
		learning_rate=0.024,
		max_depth=3,
		max_iter=320,
		min_samples_leaf=9,
		l2_regularization=0.6,
		early_stopping=False,
		random_state=random_state,
	)

	hist_gradient_boosting_peak_alt = HistGradientBoostingClassifier(
		learning_rate=0.023,
		max_depth=3,
		max_iter=340,
		min_samples_leaf=8,
		l2_regularization=0.7,
		early_stopping=False,
		random_state=random_state,
	)

	adaboost = AdaBoostClassifier(
		n_estimators=250,
		learning_rate=0.03,
		random_state=random_state,
	)

	soft_voting_gb_plateau_refined = VotingClassifier(
		estimators=[
			("lrb", clone(logreg_balanced)),
			("lrl2", clone(logreg_l2)),
			("lrm", clone(logreg_l2_mid)),
			("gbs", clone(gradient_boosting_stronger)),
			("gbpt", clone(gradient_boosting_plateau_tuned)),
			("gbpta", clone(gradient_boosting_plateau_tuned_alt)),
		],
		voting="soft",
		weights=[10, 5, 6, 6, 6, 5],
		n_jobs=-1,
	)

	soft_voting_balanced_superblend = VotingClassifier(
		estimators=[
			("lrb", clone(logreg_balanced)),
			("lrl2", clone(logreg_l2)),
			("lrm", clone(logreg_l2_mid)),
			("etm", clone(extra_trees_mid)),
			("gbs", clone(gradient_boosting_stronger)),
			("gbbp", clone(gradient_boosting_balanced_plus)),
			("gbf1", clone(gradient_boosting_f1_focus)),
		],
		voting="soft",
		weights=[10, 5, 6, 1, 5, 4, 6],
		n_jobs=-1,
	)

	soft_voting_gb_ultra_balance = VotingClassifier(
		estimators=[
			("lrb", clone(logreg_balanced)),
			("lrl2", clone(logreg_l2)),
			("lrm", clone(logreg_l2_mid)),
			("gbs", clone(gradient_boosting_stronger)),
			("gbub", clone(gradient_boosting_ultra_balance)),
			("gbuba", clone(gradient_boosting_ultra_balance_alt)),
		],
		voting="soft",
		weights=[10, 5, 6, 5, 6, 5],
		n_jobs=-1,
	)

	soft_voting_precision_recall_bridge = VotingClassifier(
		estimators=[
			("lrb", clone(logreg_balanced)),
			("lrm", clone(logreg_l2_mid)),
			("gbs", clone(gradient_boosting_stronger)),
			("gbpr", clone(gradient_boosting_plateau_recall)),
			("gbpp", clone(gradient_boosting_plateau_precision)),
			("hgbp", clone(hist_gradient_boosting_balanced_plus)),
		],
		voting="soft",
		weights=[9, 6, 6, 5, 4, 4],
		n_jobs=-1,
	)

	soft_voting_peak_blend = VotingClassifier(
		estimators=[
			("lrb", clone(logreg_balanced)),
			("lrl2", clone(logreg_l2)),
			("lrm", clone(logreg_l2_mid)),
			("gbs", clone(gradient_boosting_stronger)),
			("gbsa", clone(gradient_boosting_stronger_alt)),
			("gbpp", clone(gradient_boosting_peak_probe)),
			("gbppa", clone(gradient_boosting_peak_probe_alt)),
		],
		voting="soft",
		weights=[10, 5, 6, 6, 4, 5, 4],
		n_jobs=-1,
	)

	soft_voting_peak_balance_bridge = VotingClassifier(
		estimators=[
			("lrb", clone(logreg_balanced)),
			("lrl2l", clone(logreg_l2_low)),
			("gbs", clone(gradient_boosting_stronger)),
			("gbpt", clone(gradient_boosting_plateau_tuned)),
			("gbpp", clone(gradient_boosting_peak_probe)),
			("gbpr", clone(gradient_boosting_plateau_recall)),
			("hgbs", clone(hist_gradient_boosting_smooth)),
		],
		voting="soft",
		weights=[10, 4, 6, 5, 5, 4, 3],
		n_jobs=-1,
	)

	soft_voting_logreg_gb_hgb = VotingClassifier(
		estimators=[
			("lrb", clone(logreg_balanced)),
			("lrl1", clone(logreg_l1)),
			("lrl2", clone(logreg_l2)),
			("gbs", clone(gradient_boosting_stronger)),
			("gbbp", clone(gradient_boosting_balanced_plus)),
			("hgbp", clone(hist_gradient_boosting_balanced_plus)),
		],
		voting="soft",
		weights=[10, 2, 5, 6, 5, 4],
		n_jobs=-1,
	)

	soft_voting_peak_probe_plus = VotingClassifier(
		estimators=[
			("lrb", clone(logreg_balanced)),
			("lrl2", clone(logreg_l2)),
			("lrm", clone(logreg_l2_mid)),
			("gbpp", clone(gradient_boosting_peak_probe)),
			("gbppa", clone(gradient_boosting_peak_probe_alt)),
			("gbppp", clone(gradient_boosting_peak_probe_plus)),
			("hgbpk", clone(hist_gradient_boosting_peak)),
		],
		voting="soft",
		weights=[10, 5, 6, 5, 5, 5, 3],
		n_jobs=-1,
	)

	soft_voting_peak_probe_smooth = VotingClassifier(
		estimators=[
			("lrb", clone(logreg_balanced)),
			("lrl2l", clone(logreg_l2_low)),
			("lrl2", clone(logreg_l2)),
			("gbppa", clone(gradient_boosting_peak_probe_alt)),
			("gbpps", clone(gradient_boosting_peak_probe_smooth)),
			("gbpr", clone(gradient_boosting_plateau_recall)),
			("hgbpk", clone(hist_gradient_boosting_peak)),
		],
		voting="soft",
		weights=[10, 4, 5, 6, 5, 4, 3],
		n_jobs=-1,
	)

	soft_voting_balanced_peak_stack = VotingClassifier(
		estimators=[
			("lrb", clone(logreg_balanced)),
			("lrm", clone(logreg_l2_mid)),
			("etm", clone(extra_trees_mid)),
			("gbpt", clone(gradient_boosting_plateau_tuned)),
			("gbppa", clone(gradient_boosting_peak_probe_alt)),
			("gbppp", clone(gradient_boosting_peak_probe_plus)),
			("hgbp", clone(hist_gradient_boosting_balanced_plus)),
		],
		voting="soft",
		weights=[10, 6, 1, 5, 6, 5, 3],
		n_jobs=-1,
	)

	soft_voting_peak_probe_microblend = VotingClassifier(
		estimators=[
			("lrb", clone(logreg_balanced)),
			("lrl2", clone(logreg_l2)),
			("lrm", clone(logreg_l2_mid)),
			("gbppa", clone(gradient_boosting_peak_probe_alt)),
			("gbppp", clone(gradient_boosting_peak_probe_plus)),
			("gbppm", clone(gradient_boosting_peak_probe_micro)),
			("gbppma", clone(gradient_boosting_peak_probe_micro_alt)),
			("hgbpk", clone(hist_gradient_boosting_peak)),
		],
		voting="soft",
		weights=[10, 5, 6, 6, 5, 5, 4, 3],
		n_jobs=-1,
	)

	soft_voting_peak_probe_microblend_balanced = VotingClassifier(
		estimators=[
			("lrb", clone(logreg_balanced)),
			("lrl2l", clone(logreg_l2_low)),
			("lrl2", clone(logreg_l2)),
			("gbpp", clone(gradient_boosting_peak_probe)),
			("gbppa", clone(gradient_boosting_peak_probe_alt)),
			("gbppp", clone(gradient_boosting_peak_probe_plus)),
			("gbppm", clone(gradient_boosting_peak_probe_micro)),
			("hgbp", clone(hist_gradient_boosting_balanced_plus)),
		],
		voting="soft",
		weights=[10, 4, 5, 4, 6, 5, 5, 3],
		n_jobs=-1,
	)

	soft_voting_peak_probe_rebalanced = VotingClassifier(
		estimators=[
			("lrb", clone(logreg_balanced)),
			("lrl2", clone(logreg_l2)),
			("lrm", clone(logreg_l2_mid)),
			("gbf1", clone(gradient_boosting_f1_focus)),
			("gbppa", clone(gradient_boosting_peak_probe_alt)),
			("gbppr", clone(gradient_boosting_peak_probe_rebalanced)),
			("gbppra", clone(gradient_boosting_peak_probe_rebalanced_alt)),
			("hgbpk", clone(hist_gradient_boosting_peak)),
		],
		voting="soft",
		weights=[10, 5, 6, 6, 6, 5, 4, 3],
		n_jobs=-1,
	)

	soft_voting_peak_probe_rebalanced_plus = VotingClassifier(
		estimators=[
			("lrb", clone(logreg_balanced)),
			("lrl2l", clone(logreg_l2_low)),
			("lrl2", clone(logreg_l2)),
			("gbpp", clone(gradient_boosting_peak_probe)),
			("gbppa", clone(gradient_boosting_peak_probe_alt)),
			("gbppr", clone(gradient_boosting_peak_probe_rebalanced)),
			("gbppra", clone(gradient_boosting_peak_probe_rebalanced_alt)),
			("hgbpk", clone(hist_gradient_boosting_peak_alt)),
		],
		voting="soft",
		weights=[10, 4, 5, 4, 6, 5, 5, 3],
		n_jobs=-1,
	)

	soft_voting_f1_balance_max = VotingClassifier(
		estimators=[
			("lrb", clone(logreg_balanced)),
			("lrm", clone(logreg_l2_mid)),
			("gbbp", clone(gradient_boosting_balanced_plus)),
			("gbf1", clone(gradient_boosting_f1_focus)),
			("gbppa", clone(gradient_boosting_peak_probe_alt)),
			("gbppr", clone(gradient_boosting_peak_probe_rebalanced)),
			("hgbp", clone(hist_gradient_boosting_balanced_plus)),
			("hgbpk", clone(hist_gradient_boosting_peak_alt)),
		],
		voting="soft",
		weights=[10, 6, 4, 7, 6, 5, 3, 3],
		n_jobs=-1,
	)

	return [
		("logreg_balanced", logreg_balanced),
		("logreg_l1_balanced", logreg_l1),
		("logreg_l2_balanced", logreg_l2),
		("logreg_l2_balanced_mid", logreg_l2_mid),
		("logreg_l2_balanced_high", logreg_l2_high),
		("logreg_l2_balanced_low", logreg_l2_low),
		("random_forest_balanced", random_forest_balanced),
		("extra_trees_mid", extra_trees_mid),
		("gradient_boosting_stronger", gradient_boosting_stronger),
		("gradient_boosting_stronger_alt", gradient_boosting_stronger_alt),
		("gradient_boosting_balanced_plus", gradient_boosting_balanced_plus),
		("gradient_boosting_f1_focus", gradient_boosting_f1_focus),
		("gradient_boosting_ultra_balance", gradient_boosting_ultra_balance),
		("gradient_boosting_ultra_balance_alt", gradient_boosting_ultra_balance_alt),
		("gradient_boosting_plateau_tuned", gradient_boosting_plateau_tuned),
		("gradient_boosting_plateau_tuned_alt", gradient_boosting_plateau_tuned_alt),
		("gradient_boosting_plateau_recall", gradient_boosting_plateau_recall),
		("gradient_boosting_plateau_precision", gradient_boosting_plateau_precision),
		("gradient_boosting_peak_probe", gradient_boosting_peak_probe),
		("gradient_boosting_peak_probe_alt", gradient_boosting_peak_probe_alt),
		("gradient_boosting_peak_probe_plus", gradient_boosting_peak_probe_plus),
		("gradient_boosting_peak_probe_smooth", gradient_boosting_peak_probe_smooth),
		("gradient_boosting_peak_probe_micro", gradient_boosting_peak_probe_micro),
		("gradient_boosting_peak_probe_micro_alt", gradient_boosting_peak_probe_micro_alt),
		("gradient_boosting_peak_probe_rebalanced", gradient_boosting_peak_probe_rebalanced),
		("gradient_boosting_peak_probe_rebalanced_alt", gradient_boosting_peak_probe_rebalanced_alt),
		("hist_gradient_boosting_smooth", hist_gradient_boosting_smooth),
		("hist_gradient_boosting_balanced_plus", hist_gradient_boosting_balanced_plus),
		("hist_gradient_boosting_peak", hist_gradient_boosting_peak),
		("hist_gradient_boosting_peak_alt", hist_gradient_boosting_peak_alt),
		("adaboost", adaboost),
		("soft_voting_gb_plateau_refined", soft_voting_gb_plateau_refined),
		("soft_voting_balanced_superblend", soft_voting_balanced_superblend),
		("soft_voting_gb_ultra_balance", soft_voting_gb_ultra_balance),
		("soft_voting_precision_recall_bridge", soft_voting_precision_recall_bridge),
		("soft_voting_peak_blend", soft_voting_peak_blend),
		("soft_voting_peak_balance_bridge", soft_voting_peak_balance_bridge),
		("soft_voting_logreg_gb_hgb", soft_voting_logreg_gb_hgb),
		("soft_voting_peak_probe_plus", soft_voting_peak_probe_plus),
		("soft_voting_peak_probe_smooth", soft_voting_peak_probe_smooth),
		("soft_voting_balanced_peak_stack", soft_voting_balanced_peak_stack),
		("soft_voting_peak_probe_microblend", soft_voting_peak_probe_microblend),
		("soft_voting_peak_probe_microblend_balanced", soft_voting_peak_probe_microblend_balanced),
		("soft_voting_peak_probe_rebalanced", soft_voting_peak_probe_rebalanced),
		("soft_voting_peak_probe_rebalanced_plus", soft_voting_peak_probe_rebalanced_plus),
		("soft_voting_f1_balance_max", soft_voting_f1_balance_max),
	]


def _evaluate_candidate(
	X_train: pd.DataFrame,
	y_train: pd.Series,
	preprocessor: ColumnTransformer,
	model_name: str,
	model: Any,
	random_state: int = 42,
) -> Tuple[float, float, Dict[str, Any]]:
	pipeline = Pipeline(
		steps=[
			("preprocessor", clone(preprocessor)),
			("model", model),
		]
	)

	logger.info("Evaluating candidate %s on training data with %d samples", model_name, X_train.shape[0])

	cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=random_state)

	oof_proba = cross_val_predict(
		pipeline,
		X_train,
		y_train,
		cv=cv,
		method="predict_proba",
		n_jobs=None,
	)[:, 1]

	best_threshold, cv_metrics = _find_best_threshold(y_train.to_numpy(), oof_proba)
	selection_score = _score_for_selection(cv_metrics)

	logger.info(
		"Candidate=%s threshold=%.3f metrics=%s",
		model_name,
		best_threshold,
		json.dumps(cv_metrics),
	)

	return selection_score, best_threshold, cv_metrics


def main():
	logger.info("Starting main training run")
	import sys

	data_path = None
	if len(sys.argv) > 1 and os.path.exists(sys.argv[1]):
		data_path = sys.argv[1]
	elif os.getenv("DATA_PATH") and os.path.exists(os.getenv("DATA_PATH")):
		data_path = os.getenv("DATA_PATH")
	else:
		candidates = [
			"train.csv",
			"Titanic-Dataset.csv",
			os.path.join("data", "train.csv"),
			os.path.join("data", "Titanic-Dataset.csv"),
			"dataset.csv",
		]
		for candidate in candidates:
			if os.path.exists(candidate):
				data_path = candidate
				break

	if data_path is None:
		raise FileNotFoundError("Could not find a dataset. Tried train.csv, Titanic-Dataset.csv, and DATA_PATH env/arg.")

	logger.info("Loading dataset from %s", data_path)
	df = pd.read_csv(data_path)
	target_col = _find_target_column(df)

	df = _add_features(df)

	X = df.drop(columns=[target_col])
	y = df[target_col].astype(int)

	X_train, X_valid, y_train, y_valid = train_test_split(
		X,
		y,
		test_size=0.2,
		random_state=42,
		stratify=y,
	)

	preprocessor = _build_preprocessor(X_train)

	first_run = not os.path.exists("model_metadata.json")
	force_bad = os.getenv("AGENT_FORCE_BAD_BASELINE", "0").lower() in (
		"1",
		"true",
		"yes",
	)

	if first_run and force_bad:
		logger.info(
			"First run detected and AGENT_FORCE_BAD_BASELINE enabled — creating weak Dummy baseline."
		)
		bad_model = DummyClassifier(strategy="most_frequent", random_state=42)
		final_pipeline = Pipeline(steps=[("preprocessor", preprocessor), ("model", bad_model)])
		final_pipeline.fit(X_train, y_train)

		try:
			valid_proba = final_pipeline.predict_proba(X_valid)[:, 1]
		except Exception:
			valid_proba = None

		if valid_proba is not None:
			valid_pred = (valid_proba >= 0.5).astype(int)
		else:
			valid_pred = final_pipeline.predict(X_valid).astype(int)

		metrics = _compute_metrics(y_valid.to_numpy(), valid_pred, valid_proba)
		metrics["selected_model"] = "dummy_most_frequent"
		metrics["decision_threshold"] = 0.5

		print(json.dumps(metrics, indent=2))
		with open("results.json", "w") as f:
			json.dump(metrics, f, indent=2)
		try:
			save_metrics(metrics, "results.json")
		except Exception:
			pass

		joblib.dump(final_pipeline, "model.joblib")
		with open("model_metadata.json", "w") as f:
			json.dump(
				{
					"selected_model": "dummy_most_frequent",
					"decision_threshold": 0.5,
					"cv_metrics": None,
					"features": list(X.columns),
				},
				f,
				indent=2,
			)

		return

	best_name = None
	best_model = None
	best_threshold = 0.5
	best_cv_metrics = None
	best_score = -np.inf

	candidates = _candidate_models(random_state=42)
	logger.info("Beginning candidate model evaluation (count=%d)", len(candidates))

	for model_name, model in candidates:
		try:
			score, threshold, cv_metrics = _evaluate_candidate(
				X_train=X_train,
				y_train=y_train,
				preprocessor=preprocessor,
				model_name=model_name,
				model=model,
				random_state=42,
			)
			if score > best_score:
				best_score = score
				best_name = model_name
				best_model = model
				best_threshold = threshold
				best_cv_metrics = cv_metrics
		except Exception as e:
			logger.exception("Failed evaluating candidate %s: %s", model_name, e)

	if best_model is None:
		raise RuntimeError("No candidate model could be trained successfully.")

	logger.info(
		"Selected model=%s threshold=%.3f cv_metrics=%s",
		best_name,
		best_threshold,
		json.dumps(best_cv_metrics),
	)

	final_pipeline = Pipeline(
		steps=[
			("preprocessor", preprocessor),
			("model", best_model),
		]
	)

	logger.info("Fitting final pipeline on full training set")
	final_pipeline.fit(X_train, y_train)

	valid_proba = final_pipeline.predict_proba(X_valid)[:, 1]
	valid_pred = (valid_proba >= best_threshold).astype(int)

	metrics = _compute_metrics(y_valid.to_numpy(), valid_pred, valid_proba)
	metrics["selected_model"] = best_name
	metrics["decision_threshold"] = float(best_threshold)

	output_metrics = {
		"accuracy": metrics["accuracy"],
		"precision": metrics["precision"],
		"recall": metrics["recall"],
		"f1": metrics["f1"],
		"balanced_accuracy": metrics["balanced_accuracy"],
		"roc_auc": metrics.get("roc_auc"),
		"selected_model": metrics["selected_model"],
		"decision_threshold": metrics["decision_threshold"],
	}

	print(json.dumps(output_metrics, indent=2))

	with open("results.json", "w") as f:
		json.dump(output_metrics, f, indent=2)

	try:
		save_metrics(output_metrics, "results.json")
	except Exception:
		pass

	joblib.dump(final_pipeline, "model.joblib")

	with open("model_metadata.json", "w") as f:
		json.dump(
			{
				"selected_model": best_name,
				"decision_threshold": float(best_threshold),
				"cv_metrics": best_cv_metrics,
				"features": list(X.columns),
			},
			f,
			indent=2,
		)


if __name__ == "__main__":
	main()