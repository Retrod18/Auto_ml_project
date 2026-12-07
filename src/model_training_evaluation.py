from math import isfinite

from sklearn.metrics import accuracy_score, r2_score, silhouette_score


def train_and_evaluate_models(train_df, test_df, target_variable, problem_type, models):
    """Train candidate models, record their scores, and select the best valid result."""
    all_model_reports = {}
    best_model_name = None
    best_model_score = -1

    if target_variable and target_variable in train_df.columns:
        X_train = train_df.drop(columns=[target_variable])
        y_train = train_df[target_variable]
        X_test = test_df.drop(columns=[target_variable])
        y_test = test_df[target_variable]
    else:
        X_train = train_df
        y_train = None
        X_test = test_df
        y_test = None

    for name, model in models.items():
        try:
            if problem_type == 'clustering':
                metric = 'silhouette_score'
                labels = model.fit_predict(X_train)
                if not 2 <= len(set(labels)) < len(X_train):
                    all_model_reports[name] = {
                        metric: 'N/A (requires at least two labels and fewer labels than samples)'
                    }
                    continue
                score = silhouette_score(X_train, labels)
            else:
                model.fit(X_train, y_train)
                predictions = model.predict(X_test)
                if problem_type == 'classification':
                    metric = 'accuracy'
                    score = accuracy_score(y_test, predictions)
                elif problem_type == 'regression':
                    metric = 'r2_score'
                    score = r2_score(y_test, predictions)
                else:
                    raise ValueError(f"Unsupported problem type: {problem_type}")

            if not isfinite(score):
                all_model_reports[name] = {metric: 'N/A (undefined score)'}
                continue

            all_model_reports[name] = {metric: score}
            if best_model_name is None or score > best_model_score:
                best_model_score = score
                best_model_name = name

        except Exception as e:
            all_model_reports[name] = {'error': str(e)}

    return {
        'best_model_name': best_model_name,
        'best_model_score': best_model_score,
        'all_model_reports': all_model_reports
    }
