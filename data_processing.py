import pandas as pd
import numpy as np
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.experimental import enable_iterative_imputer
from sklearn.impute import IterativeImputer
SEED = 42
np.random.seed(SEED)

class DynamicFeatureImputer(BaseEstimator, TransformerMixin):
    """
    Creates a custom imputer for our dataset
    strategy_map: maps variable type --> names of columns that have that variable type
    variable types are the following:
    binary, categorical, discrete, continuous
    """
    def __init__(self, strategy_map=None):
        """
        strategy_map: dict specifying column types or custom rules, e.g.,
        {'binary': [...], 'categorical': [...], 'discrete': [...], 'continuous': [...]}

        fill_values: mapping from column name --> what NAN entries in that column will be filled with
        """
        self.strategy_map = strategy_map
        self.fill_values = {}
        self.mice_imputer = IterativeImputer(max_iter=10, random_state=SEED)
        self.numeric_columns = []
    
    """
    Given a dataframe and the name of the feature, return
    the proportion of entries in that feature that are filled
    """
    def calculate_percentage_filled(self, df, feature_name):
        feature_df = df[feature_name]
        filled_entries = 0
        total_entries = len(feature_df)
        for i in range(len(feature_df)):
            if pd.notna(feature_df.iloc[i]):
                filled_entries += 1
        return float(filled_entries) / float(total_entries)
    
    """
    Helper method to determine the variable type of our feature
    """    
    def get_variable_type_helper(self, feature_name):
        for var_type in self.strategy_map.keys():
            if feature_name in self.strategy_map[var_type]:
                return var_type
        raise ValueError(feature_name + " not found in strategy_map keys: " + str(self.strategy_map.keys()))

    def fit(self, X, y=None):
        # Write custom impute logic depending on the variable type
        for col_name in X.columns:
            variable_type = self.get_variable_type_helper(col_name)
            percentage_filled = self.calculate_percentage_filled(X, col_name)
            if variable_type == "binary":
                # Fill with mode(filled entries) if filled entries > 0.5
                # Otherwise, fill with "NOT RECORDED"
                if percentage_filled > 0.5:
                    self.fill_values[col_name] = X[col_name].mode()[0]
                else:
                    self.fill_values[col_name] = "NOT RECORDED"
            elif variable_type == "categorical":
                self.fill_values[col_name] = "NOT RECORDED"
            elif variable_type == "discrete":
                self.fill_values[col_name] = X[col_name].median()
            elif variable_type == "continuous":
                # Fill with median except Appendix_Diameter
                if col_name != "Appendix_Diameter":
                    self.fill_values[col_name] = X[col_name].median()
        
        # Run MICE Imputer for Appendix_Diamter, using the numeric columns as target variables
        numeric_columns = X.select_dtypes(include=[np.number]).columns
        self.mice_imputer.fit(X[numeric_columns])
        self.numeric_columns = numeric_columns

        return self

    def transform(self, X):
        # Perform all transformations on a copy of X so we still have the original
        X_copy = X.copy()

        # Perform MICE Imputation for Appendix_Diameter
        newly_filled_array = self.mice_imputer.transform(X_copy[self.numeric_columns])
        imputed_df = pd.DataFrame(
            newly_filled_array, 
            columns=self.numeric_columns,
            index=X_copy.index
        )
        X_copy["Appendix_Diameter"] = imputed_df["Appendix_Diameter"]

        # Fill in all remaining columns with median values
        for column_name, fill_val in self.fill_values.items():
            X_copy[column_name] = X_copy[column_name].fillna(fill_val)
        return X_copy


# Encoding Rules for Categorical Variables
APPENDIX_WALL_MAP = {"intact": 0, "partially raised": 1, "raised": 2, "upset": 3}
PERFORATION_MAP = {"no": 0, "not excluded": 1, "suspected": 2, "yes": 3}
SUSPECT_MAP = {"no": 0, "suspected": 1, "yes": 2}
KETONES_MAP = {"no": 0, "+": 1, "++": 2, "+++": 3}
RBC_MAP = {"no": 0, "+": 1, "++": 2, "+++": 3}
WBC_MAP = {"no": 0, "+": 1, "++": 2, "+++": 3}
PERITONITIS_MAP = {"no": 0, "local": 1, "generalized": 2}
STOOL_LEVELS = ["normal", "constipation", "diarrhea"]


"""
Takes in a single column S, and returns a dataframe with the following:
mapping: mapping from string entries --> severity level
column_name: feature name

output: | severity | not_recorded
severity: severity of entry according to maps above (integer)
not_recorded: 0/1 indicator for whether the lab was taken
"""
def convert_to_ordinal(s: pd.Series, mapping: dict, column_name: str) -> pd.DataFrame:
    severity_lst = []
    indicator_flag_lst = []
    for idx in range(len(s)):
        str_value = s.iloc[idx]
        if str_value == "NOT RECORDED":
            severity_lst.append(0)
            indicator_flag_lst.append(0)
        elif str_value in mapping.keys():
            severity_lst.append(mapping[str_value])
            indicator_flag_lst.append(1)
        else:
            raise ValueError(f"Unexpected string value {str_value} for feature {column_name}")
    dataframe_dict = {
        column_name: severity_lst,
        column_name + "_recorded": indicator_flag_lst
    }
    return pd.DataFrame(dataframe_dict, index=s.index)

"""
Takes in entire data-frame and returns a new dataframe with categorical variables mapped
df: dataframe read from excel file
categorical_columns: features which have categorical data
output: new dataframe with categorical variables converted to numerical variables
"""
def encode_categoricals(df: pd.DataFrame, categorical_columns: list[str]) -> pd.DataFrame:
    df_copy = df.copy()
    # list of ordinal dataframes to be appended
    ordinal_dataframes = []

    for col_name in categorical_columns:
        column = df[col_name]
        if col_name == "Ketones_in_Urine":
            ordinal_dataframes.append(convert_to_ordinal(column, KETONES_MAP, col_name))
        elif col_name == "RBC_in_Urine":
            ordinal_dataframes.append(convert_to_ordinal(column, RBC_MAP, col_name))
        elif col_name == "WBC_in_Urine":
            ordinal_dataframes.append(convert_to_ordinal(column, WBC_MAP, col_name))
        elif col_name == "Peritonitis":
            ordinal_dataframes.append(convert_to_ordinal(column, PERITONITIS_MAP, col_name))
        elif col_name == "Appendix_Wall_Layers":
            ordinal_dataframes.append(convert_to_ordinal(column, APPENDIX_WALL_MAP, col_name))
        elif col_name in ["Appendicular_Abscess", "Appendicolith"]:
            ordinal_dataframes.append(convert_to_ordinal(column, SUSPECT_MAP, col_name))
        elif col_name == "Perforation":
            ordinal_dataframes.append(convert_to_ordinal(column, PERFORATION_MAP, col_name))
        elif col_name == "Stool":
            # Perform one-hot encoding for values in stool
            stool = column.astype(pd.CategoricalDtype(STOOL_LEVELS))
            ordinal_dataframes.append(pd.get_dummies(stool, prefix="flag",dtype=int))
        else:
            raise ValueError(f"Unexpected categorical variable: {column}")
    df_copy = df_copy.drop(categorical_columns, axis=1)
    return pd.concat([df_copy, *ordinal_dataframes], axis=1)

# Encoding Rules for Binary variables
YES_NO = {"no": 0, "yes": 1}
BINARY_MAPS = {
    "Sex": {"female": 0, "male": 1}
}

"""
Takes in an entire dataframe and returns a new dataframe with binary variables mapped
df: dataframe where binary columns are not numeric
binary_columns: names of binary columns
"""
def encode_binaries(df: pd.DataFrame, binary_columns: list[str]) -> pd.DataFrame:
    df_copy = df.copy()
    binary_dataframes = []
    for bin_col_name in binary_columns:
        # Accessing one column should return a series
        bin_column = df[bin_col_name]
        map_to_use = YES_NO
        if bin_col_name in BINARY_MAPS.keys():
            map_to_use = BINARY_MAPS[bin_col_name]
        # Converts columns --> 0/1 for no/yes | indicator flag
        encoded_df = convert_to_ordinal(bin_column, map_to_use, bin_col_name)
        binary_dataframes.append(encoded_df)
    df_copy = df_copy.drop(columns=binary_columns)
    out = pd.concat([df_copy, *binary_dataframes], axis=1)
    # Check that the dataframe we're returning isn't mismatched and binary entries are no longer null
    assert out.index.equals(df_copy.index) and not out.isnull().any().any()
    return out
