import json
import re
from typing import Callable, Counter, Literal, overload

import nltk
import numpy as np
from textstat import textstat
from nltk.corpus import stopwords
from nltk.stem import PorterStemmer
from nltk.tokenize import word_tokenize
from pyrootutils import setup_root
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score
from sklearn.multioutput import MultiOutputClassifier
from sklearn.preprocessing import StandardScaler
from tqdm import tqdm

import pedantic

root = setup_root(__file__)
logger = pedantic.utils.get_logger()


def load_train_dataset(
    dataset: pedantic.PEDANTICDataset,
) -> tuple[list[str], list[str], np.ndarray, np.ndarray]:
    train_claim_texts = []
    train_desc_texts = []
    train_labels_binary = []
    train_labels_multi = []
    for sample_id, sample in list(dataset.samples.items()):
        if sample.dataset_split == "train":
            train_claim_texts.append(sample.claim.text)
            train_desc_texts.append(
                pedantic.utils.format_sections_list_md(sample.application.specification)
            )
            train_labels_binary.append(int(sample.is_indefinite))

            train_labels_multi.append(
                [
                    1
                    if any(
                        reason.category == category.value
                        for reason in sample.rejection.rejection_reasons
                    )
                    else 0
                    for category in pedantic.IndefinitenessCategoryEnum  # type: ignore
                ]
            )

    return (
        train_claim_texts,
        train_desc_texts,
        np.array(train_labels_binary),
        np.array(train_labels_multi),
    )


def extract_linguistic_features(claim: str, description: str) -> dict[str, float]:
    def get_pos_features(ws, unique=False):
        if unique:
            ws = list(set(ws))
        tags = [tag for word, tag in nltk.pos_tag(ws)]
        counts = Counter(tags)

        adj_plus_adv = counts["JJ"] + counts["RB"]
        verbs = counts["VB"] + counts["VBZ"] + counts["VBP"]
        adjadv_to_noun = adj_plus_adv / counts["NN"] if counts["NN"] > 0 else 0
        adjadv_to_verb = adj_plus_adv / verbs if verbs > 0 else 0

        if unique:
            return {
                "adjadv_to_noun_unique": adjadv_to_noun,
                "adjadv_to_verb_unique": adjadv_to_verb,
            }
        else:
            return {"adjadv_to_noun": adjadv_to_noun, "adjadv_to_verb": adjadv_to_verb}

    def trigger_word_features(c):
        trigger_words = [
            "means for",
            "step for",
            "mechanism for",
            "module for",
            "device for",
            "unit for",
            "component for",
            "element for",
            "member for",
            "apparatus for",
            "machine for",
            "system for",
        ]
        return {f"contains_trigger_{t.replace(' ', '_')}": int(t in c) for t in trigger_words}

    def word_in_description(cws, dws):
        counts = [dws.count(cw) for cw in cws]
        return {
            "claim_word_count_in_desc_mean": sum(counts) / len(counts),
            "claim_word_count_in_desc_min": min(counts),
            "claim_word_count_in_desc_max": max(counts),
            "claim_word_iou_desc": len(set(cws).intersection(dws)) / len(set(cws).union(set(dws))),
        }

    claim_words = word_tokenize(claim)
    description_words = description.split()

    features = {
        "dependent": int(re.search(r"claim\s+\d+", claim, re.I) is not None),
        "word_count": len(claim_words),
        "character_count": len(claim),
        "average_word_length": sum(len(word) for word in claim_words) / len(claim_words),
        "stopword_count": sum(word.lower() in stopwords.words("english") for word in claim_words),
        "stemmed_word_count": len(set(PorterStemmer().stem(word) for word in claim_words)),
        "syllable_count": sum(textstat.syllable_count(word) for word in claim_words),
        "flesch_reading_ease": textstat.flesch_reading_ease(claim),
        "flesch_kincaid_grade": textstat.flesch_kincaid_grade(claim),
        "gunning_fog": textstat.gunning_fog(claim),
        "smog_index": textstat.smog_index(claim),
        "coleman_liau_index": textstat.coleman_liau_index(claim),
        "automated_readability_index": textstat.automated_readability_index(claim),
        "dale_chall_readability_score": textstat.dale_chall_readability_score(claim),
        # **get_pos_features(description_words + claim_words),
        # **get_pos_features(description_words + claim_words, unique=True),
        "words_claim_to_description": len(claim_words) / len(description_words),
        "words_claim_to_description_unique": len(set(claim_words)) / len(set(description_words)),
        "words_to_unique_words": len(claim_words) / len(set(claim_words)),
        **trigger_word_features(claim),
        **word_in_description(claim_words, description_words),
    }

    return features


def create_tfidf_feature_extractor(
    train_texts: list[str],
) -> tuple[Callable[[list[str], list[str]], np.ndarray], np.ndarray, list[str]]:
    vectorizer = TfidfVectorizer()
    X_train = vectorizer.fit_transform(train_texts)

    def transform(cts: list[str], dts: list[str]) -> np.ndarray:
        return vectorizer.transform(cts)  # type: ignore

    return transform, X_train, vectorizer.get_feature_names_out().tolist()  # type: ignore


def create_linguistic_feature_extractor(
    train_claim_texts: list[str],
    train_desc_texts: list[str],
) -> tuple[Callable[[list[str], list[str]], np.ndarray], np.ndarray, list[str]]:
    linguistic_features = np.array(
        [
            list(extract_linguistic_features(cl, desc).values())
            for cl, desc in tqdm(
                list(zip(train_claim_texts, train_desc_texts)), desc="Extracting Ling"
            )
        ]
    )
    scaler = StandardScaler()
    linguistic_features = scaler.fit_transform(linguistic_features)

    def transform(cts: list[str], dts: list[str]) -> np.ndarray:
        features = np.array(
            [list(extract_linguistic_features(cl, desc).values()) for cl, desc in zip(cts, dts)]
        )
        return scaler.transform(features)  # type: ignore

    return (
        transform,
        linguistic_features,
        list(extract_linguistic_features(train_claim_texts[0], train_desc_texts[0]).keys()),
    )


def create_full_feature_extractor(
    train_claim_texts: list[str],
    train_desc_texts: list[str],
) -> tuple[Callable[[list[str], list[str]], np.ndarray], np.ndarray, list[str]]:
    feature_extractor_tfidf, X_train_tfidf, tfidf_feature_names = create_tfidf_feature_extractor(
        train_claim_texts
    )
    X_train_tfidf = X_train_tfidf.todense()  # type: ignore
    feature_extractor_linguistic, X_train_ling, linguistic_feature_names = (
        create_linguistic_feature_extractor(train_claim_texts, train_desc_texts)
    )

    X_train = np.asarray(np.concatenate((X_train_tfidf, X_train_ling), axis=1))

    def transform(cts: list[str], dts: list[str]) -> np.ndarray:
        features_tfidf = feature_extractor_tfidf(cts, dts).todense()  # type: ignore
        features_ling = feature_extractor_linguistic(cts, dts)
        return np.asarray(np.concatenate((features_tfidf, features_ling), axis=1))

    return transform, X_train, tfidf_feature_names + linguistic_feature_names


@overload
def train_logistic_regression(
    X_train: np.ndarray, y_train: np.ndarray, multi: Literal[False]
) -> LogisticRegression: ...


@overload
def train_logistic_regression(
    X_train: np.ndarray, y_train: np.ndarray, multi: Literal[True]
) -> MultiOutputClassifier: ...


def train_logistic_regression(
    X_train: np.ndarray, y_train: np.ndarray, multi: bool
) -> LogisticRegression | MultiOutputClassifier:
    clf = LogisticRegression(max_iter=1000)
    if multi:
        clf = MultiOutputClassifier(clf)
    clf.fit(X_train, y_train)

    if not multi:
        y_pred = clf.predict(X_train)
        train_accuracy = accuracy_score(y_train, y_pred)
        train_precision = precision_score(y_train, y_pred, average="weighted")
        train_recall = recall_score(y_train, y_pred, average="weighted")
        train_f1 = f1_score(y_train, y_pred, average="weighted")
        train_auroc = roc_auc_score(y_train, clf.predict_proba(X_train)[:, 1], multi_class="ovr")  # type: ignore

        # Print the evaluation metrics
        print("Train Accuracy:", train_accuracy)
        print("Train Precision:", train_precision)
        print("Train Recall:", train_recall)
        print("Train F1:", train_f1)
        print("Train AUROC:", train_auroc)

    return clf


def predict_and_save_results(
    dataset: pedantic.PEDANTICDataset,
    clf_binary: LogisticRegression,
    clf_multi: MultiOutputClassifier,
    feature_extractor: Callable[[list[str], list[str]], np.ndarray],
    run_name: str,
    feature_names: list[str],
):
    run_dir = root / "logs" / "runs" / run_name
    for sample_id, sample in tqdm(list(dataset.samples.items()), desc="Predicting"):
        if sample.dataset_split == "train":
            continue

        sample_dir = run_dir / "predictions" / sample.dataset_split / sample_id
        sample_dir.mkdir(parents=True, exist_ok=True)

        sample_vector = feature_extractor(
            [sample.claim.text],
            [pedantic.utils.format_sections_list_md(sample.application.specification)],
        )
        out_binary = clf_binary.predict_proba(sample_vector)
        confidence_binary = out_binary[0][1]

        reasons = []
        out_multi = clf_multi.predict_proba(sample_vector)
        probs = np.array([p[0][1] for p in out_multi])
        for prob, category in zip(probs, pedantic.IndefinitenessCategoryEnum):  # type: ignore
            reasons.append(
                pedantic.RejectionReason(
                    usc_code="112(b)",
                    category=category.value,
                    reason_text="",
                    claim_recitations=[],
                    p_indefinite=prob,
                )
            )

        pred = pedantic.ClaimExamination(
            claim=sample.claim_number, rejection_reasons=reasons, p_indefinite=confidence_binary
        )

        sample_dir.joinpath("examination.json").write_text(pred.model_dump_json(indent=4))

    weights = clf_binary.coef_[0].tolist()
    weights_dict = dict(sorted(zip(feature_names, weights), key=lambda x: abs(x[1]), reverse=True))
    run_dir.joinpath("feature_weights.json").write_text(
        json.dumps(weights_dict, indent=4, sort_keys=False)
    )


def main():
    dataset = pedantic.PEDANTICDataset()
    train_claim_texts, train_desc_texts, train_labels_binary, train_labels_multi = (
        load_train_dataset(dataset)
    )

    logger.info("Creating Full Feature Extractor")
    feature_extractor_full, X_train, full_feature_names = create_full_feature_extractor(
        train_claim_texts, train_desc_texts
    )
    logger.info("Training Logistic Regression with Full Features")
    clf_full_binary = train_logistic_regression(X_train, train_labels_binary, multi=False)
    clf_full_multi = train_logistic_regression(X_train, train_labels_multi, multi=True)
    logger.info("Predicting Logistic Regression with Full Features")
    predict_and_save_results(
        dataset,
        clf_full_binary,
        clf_full_multi,
        feature_extractor_full,
        run_name="logistic_regression_full",
        feature_names=full_feature_names,
    )

    logger.info("Creating TF-IDF feature extractor")
    feature_extractor_tfidf, X_train, tfidf_feature_names = create_tfidf_feature_extractor(
        train_claim_texts
    )
    logger.info("Training Logistic Regression with TF-IDF")
    clf_tfidf_binary = train_logistic_regression(X_train, train_labels_binary, multi=False)
    clf_tfidf_multi = train_logistic_regression(X_train, train_labels_multi, multi=True)
    logger.info("Predicting Logistic Regression with TF-IDF")
    predict_and_save_results(
        dataset,
        clf_tfidf_binary,
        clf_tfidf_multi,
        feature_extractor_tfidf,
        run_name="logistic_regression_tfidf",
        feature_names=tfidf_feature_names,
    )

    logger.info("Creating Linguistic Feature Extractor")
    feature_extractor_linguistic, X_train, linguistic_feature_names = (
        create_linguistic_feature_extractor(train_claim_texts, train_desc_texts)
    )
    logger.info("Training Logistic Regression with Linguistic Features")
    clf_linguistic_binary = train_logistic_regression(X_train, train_labels_binary, multi=False)
    clf_linguistic_multi = train_logistic_regression(X_train, train_labels_multi, multi=True)
    logger.info("Predicting Logistic Regression with Linguistic Features")
    predict_and_save_results(
        dataset,
        clf_linguistic_binary,
        clf_linguistic_multi,
        feature_extractor_linguistic,
        run_name="logistic_regression_linguistic",
        feature_names=linguistic_feature_names,
    )


if __name__ == "__main__":
    main()
