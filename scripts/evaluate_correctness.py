"""
LLM Correctness Evaluator

This script evaluates the correctness of different LLM responses by comparing them
against ground-truth responses using OpenAI's GPT-4o-mini as an evaluator.

Based on LlamaIndex's CorrectnessEvaluator methodology.
"""

import pandas as pd
import warnings
import os
import asyncio
import glob
from llama_index.core.evaluation import CorrectnessEvaluator
from llama_index.llms.openai import OpenAI
from dotenv import load_dotenv
import nest_asyncio
import time

# Apply nest_asyncio for Jupyter compatibility
nest_asyncio.apply()
warnings.filterwarnings("ignore")

# Load environment variables
load_dotenv('.env')
OPENAI_API_KEY = os.environ.get('OPENAI_API_KEY')

def setup_evaluator():
    """Setup the correctness evaluator using GPT-4o-mini."""
    try:
        print("Setting up GPT-4o-mini evaluator...")
        gpt4_mini = OpenAI(temperature=0, model="gpt-4o-mini")
        correctness_evaluator = CorrectnessEvaluator(llm=gpt4_mini)
        print("✓ Evaluator setup complete")
        return correctness_evaluator
    except Exception as e:
        print(f"❌ Error setting up evaluator: {e}")
        return None

def load_csv_data(data_path):
    """Load all CSV files from the data directory."""
    try:
        print(f"Loading CSV files from: {data_path}")

        # Find all CSV files in llm_response_data
        response_data_path = os.path.join(data_path, "llm_response_data")
        csv_files = glob.glob(os.path.join(response_data_path, "*.csv"))

        if not csv_files:
            print(f"❌ No CSV files found in {response_data_path}")
            return None

        sheets_data = {}
        ground_truth_df = None

        # Load response data
        for csv_file in csv_files:
            filename = os.path.basename(csv_file)
            sheet_name = filename.replace('.csv', '').replace('_', ' ').replace('-', ' ')

            print(f"  Loading: {filename}")
            df = pd.read_csv(csv_file)

            # Identify ground truth file
            if 'ground-truth' in filename.lower() or 'ground_truth' in filename.lower():
                ground_truth_df = df
                print(f"    → Identified as ground truth data")
            else:
                sheets_data[sheet_name] = df
                print(f"    → Added as test data: {sheet_name}")

        if ground_truth_df is None:
            print("❌ No ground truth file found. Looking for file containing 'ground-truth' or 'ground_truth'")
            return None

        # Load questions data
        questions_file = os.path.join(data_path, "questions.csv")
        if os.path.exists(questions_file):
            print(f"  Loading questions from: questions.csv")
            questions_data = pd.read_csv(questions_file)
            print(f"    → Loaded {len(questions_data)} questions")
        else:
            print("❌ No questions.csv file found in data directory")
            return None

        print("✓ CSV data loaded successfully")
        return sheets_data, ground_truth_df, questions_data

    except Exception as e:
        print(f"❌ Error loading CSV files: {e}")
        return None

async def calculate_correctness_for_sheet(evaluator, ground_truth_df, test_df, questions_df, sheet_name):
    """Calculate correctness for a specific test sheet using ground truth data."""
    results = []

    print(f"\n{'='*50}")
    print(f"Processing: {sheet_name}")
    print(f"{'='*50}")
    print(f"Ground truth questions: {len(ground_truth_df)}")
    print(f"Test questions: {len(test_df)}")

    total_questions = len(test_df)

    for idx in range(total_questions):
        try:
            pergunta_num = test_df.iloc[idx]['Pergunta']
            test_response = test_df.iloc[idx]['Resposta']

            print(f"\n[{idx+1}/{total_questions}] Processing Pergunta {pergunta_num}...")

            # Find corresponding ground truth
            gt_row = ground_truth_df[ground_truth_df['Pergunta'] == pergunta_num]
            if gt_row.empty:
                print(f"  ⚠️  Warning: No ground truth found for Pergunta {pergunta_num}")
                continue

            reference_answer = gt_row.iloc[0]['Resposta']

            # Find corresponding question
            question_row = questions_df[questions_df['Pergunta'] == pergunta_num]
            if question_row.empty:
                print(f"  ⚠️  Warning: No question found for Pergunta {pergunta_num}")
                # Use generic query as fallback
                query = f"TRL evaluation question {pergunta_num}"
            else:
                query = question_row.iloc[0]['Prompt base + Pergunta']

            print(f"  📝 Test response: {str(test_response)[:100]}...")
            print(f"  🎯 Reference answer: {str(reference_answer)[:100]}...")

            # Calculate correctness using original methodology from notebook
            start_time = time.time()
            correctness_result = await evaluator.aevaluate(
                query=query,
                response=test_response,
                reference=reference_answer,
            )
            end_time = time.time()

            print(f"  ✅ Evaluation complete in {end_time - start_time:.2f}s")
            print(f"  📊 Score: {correctness_result.score:.2f}, Passing: {correctness_result.passing}")

            result = {
                'Pergunta': pergunta_num,
                'Test_Response': test_response,
                'Reference_Answer': reference_answer,
                'Correctness_Score': correctness_result.score,
                'Correctness_Passing': correctness_result.passing,
                'Correctness_Feedback': correctness_result.feedback
            }
            results.append(result)

        except Exception as e:
            print(f"  ❌ Error evaluating Pergunta {pergunta_num}: {e}")
            continue

    return results

async def main():
    """Main function to calculate correctness for all test datasets."""

    print("🚀 Starting LLM Correctness Evaluation")
    print("="*60)

    # Setup paths
    project_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    data_path = os.path.join(project_root, "data")
    results_path = os.path.join(project_root, "results")

    # Create results directory if it doesn't exist
    os.makedirs(results_path, exist_ok=True)

    # Check API key
    if not OPENAI_API_KEY or OPENAI_API_KEY == "your_openai_api_key_here":
        print("❌ Error: Please set your OpenAI API key in the .env file")
        print("   Copy .env.example to .env and add your API key")
        return

    # Setup evaluator
    evaluator = setup_evaluator()
    if evaluator is None:
        return

    # Load data
    data_result = load_csv_data(data_path)
    if data_result is None:
        return

    sheets_data, ground_truth_df, questions_df = data_result

    print(f"\n📋 Ground truth data: {len(ground_truth_df)} questions")
    print(f"🧪 Found {len(sheets_data)} test datasets:")
    for i, sheet_name in enumerate(sheets_data.keys(), 1):
        print(f"  {i}. {sheet_name}")

    # Calculate correctness for each test dataset
    all_results = {}
    total_start_time = time.time()

    for i, (sheet_name, test_df) in enumerate(sheets_data.items(), 1):
        print(f"\n\n🔄 Processing dataset {i}/{len(sheets_data)}: {sheet_name}")

        # Skip if no 'Resposta' column
        if 'Resposta' not in test_df.columns:
            print(f"⏭️  Skipping {sheet_name}: No 'Resposta' column found")
            continue

        sheet_start_time = time.time()
        results = await calculate_correctness_for_sheet(
            evaluator, ground_truth_df, test_df, questions_df, sheet_name
        )
        sheet_end_time = time.time()

        all_results[sheet_name] = results
        print(f"✅ Dataset '{sheet_name}' completed in {sheet_end_time - sheet_start_time:.2f}s")

    total_end_time = time.time()
    print(f"\n⏱️  Total processing time: {total_end_time - total_start_time:.2f}s")

    # Calculate and display summary statistics
    print("\n" + "="*70)
    print("📊 CORRECTNESS EVALUATION SUMMARY")
    print("="*70)

    summary_data = []

    for sheet_name, results in all_results.items():
        if not results:
            continue

        total_questions = len(results)
        passing_questions = sum(1 for r in results if r['Correctness_Passing'])
        correctness_score = passing_questions / total_questions if total_questions > 0 else 0
        avg_score = sum(r['Correctness_Score'] for r in results) / total_questions if total_questions > 0 else 0

        print(f"\n📋 {sheet_name}:")
        print(f"   Total Questions: {total_questions}")
        print(f"   Passing Questions: {passing_questions}")
        print(f"   Correctness Rate: {correctness_score:.3f} ({correctness_score*100:.1f}%)")
        print(f"   Average Score: {avg_score:.3f}")

        # Show individual results
        print(f"   Detailed Results:")
        for result in results:
            status = "✅" if result['Correctness_Passing'] else "❌"
            print(f"     Question {result['Pergunta']}: {status} Score={result['Correctness_Score']:.2f}")

        summary_data.append({
            'Model': sheet_name,
            'Total_Questions': total_questions,
            'Passing_Questions': passing_questions,
            'Correctness_Rate': correctness_score,
            'Average_Score': avg_score
        })

    # Save results
    print(f"\n" + "="*70)
    print("💾 SAVING RESULTS")
    print("="*70)

    try:
        # Save detailed results as Excel
        output_excel = os.path.join(results_path, "correctness_evaluation_results.xlsx")
        with pd.ExcelWriter(output_excel, engine='openpyxl') as writer:
            # Summary sheet
            summary_df = pd.DataFrame(summary_data)
            summary_df.to_excel(writer, sheet_name='Summary', index=False)
            print(f"✅ Summary sheet saved")

            # Detailed results for each model
            for sheet_name, results in all_results.items():
                if not results:
                    continue
                results_df = pd.DataFrame(results)
                sheet_name_clean = sheet_name.replace('/', '_').replace('\\', '_')[:31]
                results_df.to_excel(writer, sheet_name=sheet_name_clean, index=False)
                print(f"✅ Detailed results for '{sheet_name}' saved")

        # Save summary as CSV
        output_csv = os.path.join(results_path, "correctness_summary.csv")
        summary_df.to_csv(output_csv, index=False)

        print(f"\n🎉 Results saved to:")
        print(f"   📊 {output_excel}")
        print(f"   📋 {output_csv}")

        # Display final summary table
        print(f"\n" + "="*70)
        print("🏁 FINAL RESULTS RANKING")
        print("="*70)
        # Sort by correctness rate descending
        summary_df_sorted = summary_df.sort_values('Correctness_Rate', ascending=False)
        print(summary_df_sorted.to_string(index=False, float_format='%.3f'))

    except Exception as e:
        print(f"❌ Error saving results: {e}")

if __name__ == "__main__":
    asyncio.run(main())