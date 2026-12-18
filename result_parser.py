import os
import json
import argparse
import pandas as pd

parser = argparse.ArgumentParser()
parser.add_argument('--folder_path', type=str, default='exp_name')
parser.add_argument('--output_csv_path', type=str, default='output.csv')
args = parser.parse_args()

folder_path = args.folder_path
output_csv_path = args.output_csv_path

data = []

for filename in os.listdir(folder_path):
    if filename.endswith('.json'):
        file_path = os.path.join(folder_path, filename)
        
        with open(file_path, 'r') as file:
            json_data = json.load(file)

        try:
            task_name = json_data.get('task_name')
            scores = json_data['scores']['test'][0]
            
            score_data = {
                'task_name': task_name,

                'ndcg_at_1': scores['ndcg_at_1'],
                'ndcg_at_3': scores['ndcg_at_3'],
                'ndcg_at_5': scores['ndcg_at_5'],
                'ndcg_at_10': scores['ndcg_at_10'],
                'ndcg_at_100': scores['ndcg_at_100'],

                'recall_at_1': scores['recall_at_1'],
                'recall_at_3': scores['recall_at_3'],
                'recall_at_5': scores['recall_at_5'],
                'recall_at_10': scores['recall_at_10'],
                'recall_at_100': scores['recall_at_100'],

                'precision_at_1': scores['precision_at_1'],
                'precision_at_3': scores['precision_at_3'],
                'precision_at_5': scores['precision_at_5'],
                'precision_at_10': scores['precision_at_10'],
                'precision_at_100': scores['precision_at_100'],

                'mrr_at_1': scores['mrr_at_1'],
                'mrr_at_3': scores['mrr_at_3'],
                'mrr_at_5': scores['mrr_at_5'],
                'mrr_at_10': scores['mrr_at_10'],
                'mrr_at_100': scores['mrr_at_100'],
             }
            
            data.append(score_data)
        except:
            print(f"Error processing file: {file_path}")
            continue

df = pd.DataFrame(data)
df.sort_values(by='task_name', inplace=True)
df.to_csv(output_csv_path, index=False)

print(f"Data successfully saved to {output_csv_path}")