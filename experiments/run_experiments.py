"""
AspectFL Experiment Runner

This module provides utilities for running experiments with the AspectFL framework,
collecting results, and generating comprehensive analysis and visualizations.
"""

import os
import time
import logging
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from typing import Dict, Any, List, Tuple, Optional
from datetime import datetime

from aspectfl.core.base import FederatedLearningCoordinator
from experiments.healthcare_case_study import (
    setup_healthcare_case_study,
    run_healthcare_case_study
)
from experiments.financial_case_study import (
    setup_financial_case_study,
    run_financial_case_study
)

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)


def run_all_experiments(
    base_results_dir: str = None,
    healthcare_rounds: int = 10,
    financial_rounds: int = 15,
    healthcare_institutions: int = 3,
    financial_institutions: int = 4,
    with_aspects: bool = True,
    without_aspects: bool = True
) -> Dict[str, Any]:
    """
    Run all experiments for the AspectFL framework.
    
    Args:
        base_results_dir: Base directory for saving results
        healthcare_rounds: Number of rounds for healthcare case study
        financial_rounds: Number of rounds for financial case study
        healthcare_institutions: Number of institutions for healthcare case study
        financial_institutions: Number of institutions for financial case study
        with_aspects: Whether to run experiments with aspects
        without_aspects: Whether to run experiments without aspects
        
    Returns:
        Dict[str, Any]: Combined results from all experiments
    """
    # Create results directory if needed
    if base_results_dir is None:
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        base_results_dir = os.path.join(os.getcwd(), "results", f"aspectfl_experiments_{timestamp}")
    
    os.makedirs(base_results_dir, exist_ok=True)
    
    # Initialize combined results
    combined_results = {
        "healthcare": {
            "with_aspects": None,
            "without_aspects": None
        },
        "financial": {
            "with_aspects": None,
            "without_aspects": None
        }
    }
    
    # Run healthcare experiments
    if with_aspects:
        logger.info("Running healthcare case study with aspects")
        healthcare_results_dir = os.path.join(base_results_dir, "healthcare_with_aspects")
        
        nodes, aggregator, coordinator = setup_healthcare_case_study(
            num_institutions=healthcare_institutions,
            provenance_tracking=True
        )
        
        results = run_healthcare_case_study(
            coordinator=coordinator,
            num_rounds=healthcare_rounds,
            save_results=True,
            results_dir=healthcare_results_dir
        )
        
        combined_results["healthcare"]["with_aspects"] = results
    
    if without_aspects:
        logger.info("Running healthcare case study without aspects")
        healthcare_results_dir = os.path.join(base_results_dir, "healthcare_without_aspects")
        
        nodes, aggregator, coordinator = setup_healthcare_case_study(
            num_institutions=healthcare_institutions,
            provenance_tracking=False,
            fair_requirements=None,
            security_policies=None,
            institutional_policies=None
        )
        
        results = run_healthcare_case_study(
            coordinator=coordinator,
            num_rounds=healthcare_rounds,
            save_results=True,
            results_dir=healthcare_results_dir
        )
        
        combined_results["healthcare"]["without_aspects"] = results
    
    # Run financial experiments
    if with_aspects:
        logger.info("Running financial case study with aspects")
        financial_results_dir = os.path.join(base_results_dir, "financial_with_aspects")
        
        nodes, aggregator, coordinator = setup_financial_case_study(
            num_institutions=financial_institutions,
            provenance_tracking=True
        )
        
        results = run_financial_case_study(
            coordinator=coordinator,
            num_rounds=financial_rounds,
            save_results=True,
            results_dir=financial_results_dir
        )
        
        combined_results["financial"]["with_aspects"] = results
    
    if without_aspects:
        logger.info("Running financial case study without aspects")
        financial_results_dir = os.path.join(base_results_dir, "financial_without_aspects")
        
        nodes, aggregator, coordinator = setup_financial_case_study(
            num_institutions=financial_institutions,
            provenance_tracking=False,
            fair_requirements=None,
            security_policies=None,
            institutional_policies=None
        )
        
        results = run_financial_case_study(
            coordinator=coordinator,
            num_rounds=financial_rounds,
            save_results=True,
            results_dir=financial_results_dir
        )
        
        combined_results["financial"]["without_aspects"] = results
    
    # Generate comparative analysis
    if with_aspects and without_aspects:
        generate_comparative_analysis(combined_results, base_results_dir)
    
    return combined_results


def generate_comparative_analysis(
    combined_results: Dict[str, Any],
    output_dir: str
) -> None:
    """
    Generate comparative analysis between experiments with and without aspects.
    
    Args:
        combined_results: Combined results from all experiments
        output_dir: Directory to save analysis results
    """
    # Create analysis directory
    analysis_dir = os.path.join(output_dir, "comparative_analysis")
    os.makedirs(analysis_dir, exist_ok=True)
    
    # Healthcare comparative analysis
    if combined_results["healthcare"]["with_aspects"] and combined_results["healthcare"]["without_aspects"]:
        healthcare_with = combined_results["healthcare"]["with_aspects"]
        healthcare_without = combined_results["healthcare"]["without_aspects"]
        
        # Compare global accuracy
        plt.figure(figsize=(10, 6))
        plt.plot(healthcare_with["rounds"], healthcare_with["global_accuracy"], 'b-', linewidth=2, label='With Aspects')
        plt.plot(healthcare_without["rounds"], healthcare_without["global_accuracy"], 'r--', linewidth=2, label='Without Aspects')
        plt.xlabel('Round', fontsize=12)
        plt.ylabel('Global Accuracy', fontsize=12)
        plt.title('Healthcare: Global Accuracy Comparison', fontsize=14, fontweight='bold')
        plt.legend(fontsize=10)
        plt.grid(True)
        plt.tight_layout()
        plt.savefig(os.path.join(analysis_dir, 'healthcare_accuracy_comparison.png'), dpi=300)
        plt.close()
        
        # Compare F1 scores
        plt.figure(figsize=(10, 6))
        plt.plot(healthcare_with["rounds"], healthcare_with["global_f1_score"], 'b-', linewidth=2, label='With Aspects')
        plt.plot(healthcare_without["rounds"], healthcare_without["global_f1_score"], 'r--', linewidth=2, label='Without Aspects')
        plt.xlabel('Round', fontsize=12)
        plt.ylabel('Global F1 Score', fontsize=12)
        plt.title('Healthcare: Global F1 Score Comparison', fontsize=14, fontweight='bold')
        plt.legend(fontsize=10)
        plt.grid(True)
        plt.tight_layout()
        plt.savefig(os.path.join(analysis_dir, 'healthcare_f1_comparison.png'), dpi=300)
        plt.close()
        
        # Compare training times
        plt.figure(figsize=(10, 6))
        plt.bar(np.array(healthcare_with["rounds"]) - 0.2, healthcare_with["training_times"], width=0.4, color='blue', label='With Aspects')
        plt.bar(np.array(healthcare_without["rounds"]) + 0.2, healthcare_without["training_times"], width=0.4, color='red', label='Without Aspects')
        plt.xlabel('Round', fontsize=12)
        plt.ylabel('Training Time (seconds)', fontsize=12)
        plt.title('Healthcare: Training Time Comparison', fontsize=14, fontweight='bold')
        plt.legend(fontsize=10)
        plt.grid(True, axis='y')
        plt.tight_layout()
        plt.savefig(os.path.join(analysis_dir, 'healthcare_time_comparison.png'), dpi=300)
        plt.close()
        
        # Save comparative metrics as CSV
        healthcare_comp_df = pd.DataFrame({
            "Round": healthcare_with["rounds"],
            "Accuracy_With_Aspects": healthcare_with["global_accuracy"],
            "Accuracy_Without_Aspects": healthcare_without["global_accuracy"],
            "F1_With_Aspects": healthcare_with["global_f1_score"],
            "F1_Without_Aspects": healthcare_without["global_f1_score"],
            "Time_With_Aspects": healthcare_with["training_times"],
            "Time_Without_Aspects": healthcare_without["training_times"]
        })
        
        healthcare_comp_df["Accuracy_Improvement"] = healthcare_comp_df["Accuracy_With_Aspects"] - healthcare_comp_df["Accuracy_Without_Aspects"]
        healthcare_comp_df["F1_Improvement"] = healthcare_comp_df["F1_With_Aspects"] - healthcare_comp_df["F1_Without_Aspects"]
        healthcare_comp_df["Time_Overhead"] = healthcare_comp_df["Time_With_Aspects"] - healthcare_comp_df["Time_Without_Aspects"]
        
        healthcare_comp_path = os.path.join(analysis_dir, "healthcare_comparative_metrics.csv")
        healthcare_comp_df.to_csv(healthcare_comp_path, index=False)
        logger.info(f"Saved healthcare comparative metrics to {healthcare_comp_path}")
    
    # Financial comparative analysis
    if combined_results["financial"]["with_aspects"] and combined_results["financial"]["without_aspects"]:
        financial_with = combined_results["financial"]["with_aspects"]
        financial_without = combined_results["financial"]["without_aspects"]
        
        # Compare global AUC
        plt.figure(figsize=(10, 6))
        plt.plot(financial_with["rounds"], financial_with["global_auc"], 'b-', linewidth=2, label='With Aspects')
        plt.plot(financial_without["rounds"], financial_without["global_auc"], 'r--', linewidth=2, label='Without Aspects')
        plt.xlabel('Round', fontsize=12)
        plt.ylabel('Global AUC', fontsize=12)
        plt.title('Financial: Global AUC Comparison', fontsize=14, fontweight='bold')
        plt.legend(fontsize=10)
        plt.grid(True)
        plt.tight_layout()
        plt.savefig(os.path.join(analysis_dir, 'financial_auc_comparison.png'), dpi=300)
        plt.close()
        
        # Compare precision-recall
        plt.figure(figsize=(10, 6))
        plt.plot(financial_with["global_recall"], financial_with["global_precision"], 'bo-', linewidth=2, label='With Aspects')
        plt.plot(financial_without["global_recall"], financial_without["global_precision"], 'ro-', linewidth=2, label='Without Aspects')
        plt.xlabel('Recall', fontsize=12)
        plt.ylabel('Precision', fontsize=12)
        plt.title('Financial: Precision-Recall Comparison', fontsize=14, fontweight='bold')
        plt.legend(fontsize=10)
        plt.grid(True)
        plt.tight_layout()
        plt.savefig(os.path.join(analysis_dir, 'financial_precision_recall_comparison.png'), dpi=300)
        plt.close()
        
        # Compare training times
        plt.figure(figsize=(10, 6))
        plt.bar(np.array(financial_with["rounds"]) - 0.2, financial_with["training_times"], width=0.4, color='blue', label='With Aspects')
        plt.bar(np.array(financial_without["rounds"]) + 0.2, financial_without["training_times"], width=0.4, color='red', label='Without Aspects')
        plt.xlabel('Round', fontsize=12)
        plt.ylabel('Training Time (seconds)', fontsize=12)
        plt.title('Financial: Training Time Comparison', fontsize=14, fontweight='bold')
        plt.legend(fontsize=10)
        plt.grid(True, axis='y')
        plt.tight_layout()
        plt.savefig(os.path.join(analysis_dir, 'financial_time_comparison.png'), dpi=300)
        plt.close()
        
        # Save comparative metrics as CSV
        financial_comp_df = pd.DataFrame({
            "Round": financial_with["rounds"],
            "AUC_With_Aspects": financial_with["global_auc"],
            "AUC_Without_Aspects": financial_without["global_auc"],
            "Precision_With_Aspects": financial_with["global_precision"],
            "Precision_Without_Aspects": financial_without["global_precision"],
            "Recall_With_Aspects": financial_with["global_recall"],
            "Recall_Without_Aspects": financial_without["global_recall"],
            "Time_With_Aspects": financial_with["training_times"],
            "Time_Without_Aspects": financial_without["training_times"]
        })
        
        financial_comp_df["AUC_Improvement"] = financial_comp_df["AUC_With_Aspects"] - financial_comp_df["AUC_Without_Aspects"]
        financial_comp_df["Precision_Improvement"] = financial_comp_df["Precision_With_Aspects"] - financial_comp_df["Precision_Without_Aspects"]
        financial_comp_df["Recall_Improvement"] = financial_comp_df["Recall_With_Aspects"] - financial_comp_df["Recall_Without_Aspects"]
        financial_comp_df["Time_Overhead"] = financial_comp_df["Time_With_Aspects"] - financial_comp_df["Time_Without_Aspects"]
        
        financial_comp_path = os.path.join(analysis_dir, "financial_comparative_metrics.csv")
        financial_comp_df.to_csv(financial_comp_path, index=False)
        logger.info(f"Saved financial comparative metrics to {financial_comp_path}")
    
    # Generate summary statistics
    generate_summary_statistics(combined_results, analysis_dir)


def generate_summary_statistics(
    combined_results: Dict[str, Any],
    output_dir: str
) -> None:
    """
    Generate summary statistics for all experiments.
    
    Args:
        combined_results: Combined results from all experiments
        output_dir: Directory to save summary statistics
    """
    summary = {
        "healthcare": {},
        "financial": {}
    }
    
    # Healthcare summary
    if combined_results["healthcare"]["with_aspects"]:
        with_aspects = combined_results["healthcare"]["with_aspects"]
        
        summary["healthcare"]["with_aspects"] = {
            "final_accuracy": with_aspects["global_accuracy"][-1],
            "final_f1_score": with_aspects["global_f1_score"][-1],
            "avg_training_time": np.mean(with_aspects["training_times"]),
            "fair_compliance": with_aspects["fair_compliance"][-1] if "fair_compliance" in with_aspects else None,
            "total_security_issues": sum(with_aspects["security_issues"]) if "security_issues" in with_aspects else None,
            "total_policy_issues": sum(with_aspects["policy_issues"]) if "policy_issues" in with_aspects else None
        }
    
    if combined_results["healthcare"]["without_aspects"]:
        without_aspects = combined_results["healthcare"]["without_aspects"]
        
        summary["healthcare"]["without_aspects"] = {
            "final_accuracy": without_aspects["global_accuracy"][-1],
            "final_f1_score": without_aspects["global_f1_score"][-1],
            "avg_training_time": np.mean(without_aspects["training_times"])
        }
    
    # Financial summary
    if combined_results["financial"]["with_aspects"]:
        with_aspects = combined_results["financial"]["with_aspects"]
        
        summary["financial"]["with_aspects"] = {
            "final_auc": with_aspects["global_auc"][-1],
            "final_precision": with_aspects["global_precision"][-1],
            "final_recall": with_aspects["global_recall"][-1],
            "final_f1_score": with_aspects["global_f1_score"][-1],
            "avg_training_time": np.mean(with_aspects["training_times"]),
            "fair_compliance": with_aspects["fair_compliance"][-1] if "fair_compliance" in with_aspects else None,
            "total_security_issues": sum(with_aspects["security_issues"]) if "security_issues" in with_aspects else None,
            "total_policy_issues": sum(with_aspects["policy_issues"]) if "policy_issues" in with_aspects else None
        }
    
    if combined_results["financial"]["without_aspects"]:
        without_aspects = combined_results["financial"]["without_aspects"]
        
        summary["financial"]["without_aspects"] = {
            "final_auc": without_aspects["global_auc"][-1],
            "final_precision": without_aspects["global_precision"][-1],
            "final_recall": without_aspects["global_recall"][-1],
            "final_f1_score": without_aspects["global_f1_score"][-1],
            "avg_training_time": np.mean(without_aspects["training_times"])
        }
    
    # Calculate improvements
    if "with_aspects" in summary["healthcare"] and "without_aspects" in summary["healthcare"]:
        summary["healthcare"]["improvements"] = {
            "accuracy_improvement": summary["healthcare"]["with_aspects"]["final_accuracy"] - summary["healthcare"]["without_aspects"]["final_accuracy"],
            "f1_improvement": summary["healthcare"]["with_aspects"]["final_f1_score"] - summary["healthcare"]["without_aspects"]["final_f1_score"],
            "time_overhead": summary["healthcare"]["with_aspects"]["avg_training_time"] - summary["healthcare"]["without_aspects"]["avg_training_time"],
            "time_overhead_percent": (summary["healthcare"]["with_aspects"]["avg_training_time"] / summary["healthcare"]["without_aspects"]["avg_training_time"] - 1) * 100
        }
    
    if "with_aspects" in summary["financial"] and "without_aspects" in summary["financial"]:
        summary["financial"]["improvements"] = {
            "auc_improvement": summary["financial"]["with_aspects"]["final_auc"] - summary["financial"]["without_aspects"]["final_auc"],
            "precision_improvement": summary["financial"]["with_aspects"]["final_precision"] - summary["financial"]["without_aspects"]["final_precision"],
            "recall_improvement": summary["financial"]["with_aspects"]["final_recall"] - summary["financial"]["without_aspects"]["final_recall"],
            "f1_improvement": summary["financial"]["with_aspects"]["final_f1_score"] - summary["financial"]["without_aspects"]["final_f1_score"],
            "time_overhead": summary["financial"]["with_aspects"]["avg_training_time"] - summary["financial"]["without_aspects"]["avg_training_time"],
            "time_overhead_percent": (summary["financial"]["with_aspects"]["avg_training_time"] / summary["financial"]["without_aspects"]["avg_training_time"] - 1) * 100
        }
    
    # Save summary as CSV
    rows = []
    
    # Healthcare summary rows
    if "with_aspects" in summary["healthcare"]:
        rows.append({
            "Domain": "Healthcare",
            "Configuration": "With Aspects",
            "Final_Accuracy": summary["healthcare"]["with_aspects"]["final_accuracy"],
            "Final_F1_Score": summary["healthcare"]["with_aspects"]["final_f1_score"],
            "Avg_Training_Time": summary["healthcare"]["with_aspects"]["avg_training_time"],
            "FAIR_Compliance": summary["healthcare"]["with_aspects"]["fair_compliance"],
            "Total_Security_Issues": summary["healthcare"]["with_aspects"]["total_security_issues"],
            "Total_Policy_Issues": summary["healthcare"]["with_aspects"]["total_policy_issues"]
        })
    
    if "without_aspects" in summary["healthcare"]:
        rows.append({
            "Domain": "Healthcare",
            "Configuration": "Without Aspects",
            "Final_Accuracy": summary["healthcare"]["without_aspects"]["final_accuracy"],
            "Final_F1_Score": summary["healthcare"]["without_aspects"]["final_f1_score"],
            "Avg_Training_Time": summary["healthcare"]["without_aspects"]["avg_training_time"],
            "FAIR_Compliance": None,
            "Total_Security_Issues": None,
            "Total_Policy_Issues": None
        })
    
    if "improvements" in summary["healthcare"]:
        rows.append({
            "Domain": "Healthcare",
            "Configuration": "Improvement",
            "Final_Accuracy": summary["healthcare"]["improvements"]["accuracy_improvement"],
            "Final_F1_Score": summary["healthcare"]["improvements"]["f1_improvement"],
            "Avg_Training_Time": summary["healthcare"]["improvements"]["time_overhead"],
            "FAIR_Compliance": None,
            "Total_Security_Issues": None,
            "Total_Policy_Issues": None
        })
    
    # Financial summary rows
    if "with_aspects" in summary["financial"]:
        rows.append({
            "Domain": "Financial",
            "Configuration": "With Aspects",
            "Final_AUC": summary["financial"]["with_aspects"]["final_auc"],
            "Final_Precision": summary["financial"]["with_aspects"]["final_precision"],
            "Final_Recall": summary["financial"]["with_aspects"]["final_recall"],
            "Final_F1_Score": summary["financial"]["with_aspects"]["final_f1_score"],
            "Avg_Training_Time": summary["financial"]["with_aspects"]["avg_training_time"],
            "FAIR_Compliance": summary["financial"]["with_aspects"]["fair_compliance"],
            "Total_Security_Issues": summary["financial"]["with_aspects"]["total_security_issues"],
            "Total_Policy_Issues": summary["financial"]["with_aspects"]["total_policy_issues"]
        })
    
    if "without_aspects" in summary["financial"]:
        rows.append({
            "Domain": "Financial",
            "Configuration": "Without Aspects",
            "Final_AUC": summary["financial"]["without_aspects"]["final_auc"],
            "Final_Precision": summary["financial"]["without_aspects"]["final_precision"],
            "Final_Recall": summary["financial"]["without_aspects"]["final_recall"],
            "Final_F1_Score": summary["financial"]["without_aspects"]["final_f1_score"],
            "Avg_Training_Time": summary["financial"]["without_aspects"]["avg_training_time"],
            "FAIR_Compliance": None,
            "Total_Security_Issues": None,
            "Total_Policy_Issues": None
        })
    
    if "improvements" in summary["financial"]:
        rows.append({
            "Domain": "Financial",
            "Configuration": "Improvement",
            "Final_AUC": summary["financial"]["improvements"]["auc_improvement"],
            "Final_Precision": summary["financial"]["improvements"]["precision_improvement"],
            "Final_Recall": summary["financial"]["improvements"]["recall_improvement"],
            "Final_F1_Score": summary["financial"]["improvements"]["f1_improvement"],
            "Avg_Training_Time": summary["financial"]["improvements"]["time_overhead"],
            "FAIR_Compliance": None,
            "Total_Security_Issues": None,
            "Total_Policy_Issues": None
        })
    
    # Save summary as CSV
    summary_df = pd.DataFrame(rows)
    summary_path = os.path.join(output_dir, "summary_statistics.csv")
    summary_df.to_csv(summary_path, index=False)
    logger.info(f"Saved summary statistics to {summary_path}")
    
    # Generate summary plots
    if "improvements" in summary["healthcare"] and "improvements" in summary["financial"]:
        # Performance improvement comparison
        plt.figure(figsize=(10, 6))
        
        # Healthcare improvements
        healthcare_metrics = ["Accuracy", "F1 Score"]
        healthcare_values = [
            summary["healthcare"]["improvements"]["accuracy_improvement"] * 100,  # Convert to percentage
            summary["healthcare"]["improvements"]["f1_improvement"] * 100         # Convert to percentage
        ]
        
        # Financial improvements
        financial_metrics = ["AUC", "Precision", "Recall", "F1 Score"]
        financial_values = [
            summary["financial"]["improvements"]["auc_improvement"] * 100,        # Convert to percentage
            summary["financial"]["improvements"]["precision_improvement"] * 100,   # Convert to percentage
            summary["financial"]["improvements"]["recall_improvement"] * 100,      # Convert to percentage
            summary["financial"]["improvements"]["f1_improvement"] * 100           # Convert to percentage
        ]
        
        # Plot healthcare improvements
        plt.subplot(1, 2, 1)
        plt.bar(healthcare_metrics, healthcare_values, color='blue')
        plt.title('Healthcare Performance Improvements', fontsize=12)
        plt.ylabel('Improvement (%)', fontsize=10)
        plt.grid(True, axis='y')
        
        # Plot financial improvements
        plt.subplot(1, 2, 2)
        plt.bar(financial_metrics, financial_values, color='green')
        plt.title('Financial Performance Improvements', fontsize=12)
        plt.ylabel('Improvement (%)', fontsize=10)
        plt.grid(True, axis='y')
        
        plt.tight_layout()
        plt.savefig(os.path.join(output_dir, 'performance_improvements.png'), dpi=300)
        plt.close()
        
        # Time overhead comparison
        plt.figure(figsize=(8, 6))
        domains = ["Healthcare", "Financial"]
        time_overheads = [
            summary["healthcare"]["improvements"]["time_overhead_percent"],
            summary["financial"]["improvements"]["time_overhead_percent"]
        ]
        
        plt.bar(domains, time_overheads, color=['blue', 'green'])
        plt.title('Computational Overhead of AspectFL', fontsize=14, fontweight='bold')
        plt.ylabel('Time Overhead (%)', fontsize=12)
        plt.grid(True, axis='y')
        plt.tight_layout()
        plt.savefig(os.path.join(output_dir, 'time_overhead_comparison.png'), dpi=300)
        plt.close()


if __name__ == "__main__":
    # Run all experiments
    combined_results = run_all_experiments(
        healthcare_rounds=10,
        financial_rounds=15,
        healthcare_institutions=3,
        financial_institutions=4
    )
    
    print("All experiments completed successfully!")
