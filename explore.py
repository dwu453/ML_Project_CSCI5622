import pandas as pd

# Maps feature name --> type of variable
feature_type_map = {
  "Age": "continuous",
  "BMI": "continuous",
  "Sex": "binary",
  "Height": "continuous",
  "Weight": "continuous",
  "Length_of_Stay": "continuous",
  "Management": "categorical",
  "Severity": "binary",
  "Diagnosis_Presumptive": "text",
  "Diagnosis": "binary",
  "Alvarado_Score": "discrete",
  "Paedriatic_Appendicitis_Score": "discrete",
  "Appendix_on_US": "binary",
  "Appendix_Diameter": "continuous",
  "Migratory_Pain": "binary",
  "Lower_Right_Abd_Pain": "binary",
  "Contralateral_Rebound_Tenderness": "binary",
  "Coughing_Pain": "binary",
  "Nausea": "binary",
  "Loss_of_Appetite": "binary",
  "Body_Temperature": "continuous",
  "WBC_Count": "continuous",
  "Neutrophil_Percentage": "continuous",
  "Segmented_Neutrophils": "continuous",
  "Neutrophilia": "binary",
  "RBC_Count": "continuous",
  "Hemoglobin": "continuous",
  "RDW": "continuous",
  "Thrombocyte_Count": "continuous",
  "Ketones_in_Urine": "categorical",
  "RBC_in_Urine": "categorical",
  "WBC_in_Urine": "categorical",
  "CRP": "continuous",
  "Dysuria": "binary",
  "Stool": "categorical",
  "Peritonitis": "categorical",
  "Psoas_Sign": "binary",
  "Ipsilateral_Rebound_Tenderness": "binary",
  "US_Performed": "binary",
  "US_Number": "discrete",
  "Free_Fluids": "binary",
  "Appendix_Wall_Layers": "categorical",
  "Target_Sign": "binary",
  "Appendicolith": "categorical",
  "Perfusion": "categorical",
  "Perforation": "categorical",
  "Surrounding_Tissue_Reaction": "binary",
  "Appendicular_Abscess": "categorical",
  "Abscess_Location": "text",
  "Pathological_Lymph_Nodes": "binary",
  "Lymph_Nodes_Location": "text",
  "Bowel_Wall_Thickening": "binary",
  "Conglomerate_of_Bowel_Loops": "binary",
  "Ileus": "binary",
  "Coprostasis": "binary",
  "Meteorism": "binary",
  "Enteritis": "binary",
  "Gynecological_Findings": "text"
}

# US_Number: corresponds to ultrasound image id found in US_Pictures
catagories = ["binary", "text", "categorical", "discrete", "continuous"]

# Returns a map from variable type --> features that have the variable type
def split_feature_by_type(df, catagories=catagories):
  total_columns = 0
  var_type_to_feature_map = {}
  for catagory_type in catagories:
    # Take intersection of features in strategy map and dataframe
    strat_features = [feature for feature, variable_type in feature_type_map.items() if variable_type == catagory_type]
    matches = []
    for f in strat_features:
      if f in df.columns:
        matches.append(f)
    var_type_to_feature_map[catagory_type] = matches
    total_columns += len(matches)
  assert(total_columns == len(df.columns))
  return var_type_to_feature_map

# Gets the percentage of filled values for each feature
def percentage_map(df):
  total_rows = len(df)
  filled_values_map = {}
  column_lst = df.columns
  for column_name in column_lst:
    cnt = 0
    cur_column = df[column_name]
    for i in range(len(cur_column)):
      if not pd.isna(cur_column.iloc[i]):
        cnt += 1
    filled_values_map[column_name] = float(cnt) / float(total_rows) * 100
  return filled_values_map

# Creates a dataframe that displays feature name | percentage filled | variable type
def construct_results_dataframe(df):
  p_map = percentage_map(df)
  info_df = pd.DataFrame.from_dict(p_map, orient='index', columns=['percentage'])
  info_df['var_type'] = info_df.index.map(feature_type_map)
  return info_df








