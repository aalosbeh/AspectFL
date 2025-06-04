"""
AspectFL Financial Services Case Study

This module implements a real-world case study for the AspectFL framework
in the financial services domain, focusing on collaborative fraud detection
while ensuring FAIR compliance, security, and institutional policy enforcement.
"""

import logging
import time
import os
import numpy as np
import pandas as pd
from typing import Dict, Any, List, Tuple, Optional
import matplotlib.pyplot as plt
import seaborn as sns

from aspectfl.core.base import (
    JoinPoint, Pointcut, Advice, Aspect, AspectWeaver,
    FederatedNode, FederatedAggregator, FederatedLearningCoordinator
)
from aspectfl.aspects.fair import (
    create_metadata_completeness_aspect,
    create_accessibility_verification_aspect,
    create_interoperability_assessment_aspect,
    create_reusability_tracking_aspect,
    create_fair_compliance_monitoring_aspect
)
from aspectfl.aspects.security import (
    create_security_policy_enforcement_aspect,
    create_model_integrity_verification_aspect,
    create_privacy_preserving_check_aspect,
    create_audit_logging_aspect
)
from aspectfl.aspects.provenance import (
    create_provenance_tracking_aspect,
    create_provenance_aware_aggregation_aspect,
    ProvenanceGraph
)
from aspectfl.aspects.institutional import (
    create_institutional_policy_enforcement_aspect,
    create_policy_conflict_resolution_aspect,
    create_data_sovereignty_protection_aspect
)

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)


class FraudDetectionModel:
    """
    Simulated fraud detection model for financial transactions.
    
    This class simulates a machine learning model for fraud detection,
    providing methods for training, evaluation, and prediction.
    """
    
    def __init__(self, model_type: str = "gradient_boosting", parameters: Dict[str, Any] = None):
        """
        Initialize a new fraud detection model.
        
        Args:
            model_type: Type of model to simulate
            parameters: Model parameters
        """
        self.model_type = model_type
        self.parameters = parameters or {}
        self.trained = False
        self.accuracy = 0.0
        self.precision = 0.0
        self.recall = 0.0
        self.f1_score = 0.0
        self.auc = 0.0
        self.training_time = 0.0
    
    def train(self, data: Dict[str, Any], epochs: int = 10) -> Dict[str, Any]:
        """
        Train the model on the provided data.
        
        Args:
            data: Training data
            epochs: Number of training epochs
            
        Returns:
            Dict[str, Any]: Training metrics
        """
        # Simulate training process
        start_time = time.time()
        
        # Simulate different convergence rates based on data size and class imbalance
        data_size = data.get("size", 1000)
        class_imbalance = data.get("class_imbalance", 0.1)  # Proportion of fraud cases
        
        # More data and balanced classes lead to better models
        base_accuracy = 0.75 + 0.15 * (data_size / 10000) - 0.1 * (0.1 / max(0.01, class_imbalance))
        base_precision = 0.7 + 0.2 * (data_size / 10000) - 0.05 * (0.1 / max(0.01, class_imbalance))
        base_recall = 0.65 + 0.25 * (data_size / 10000) - 0.15 * (0.1 / max(0.01, class_imbalance))
        
        # Simulate training progress
        for epoch in range(epochs):
            # Simulate metrics improvement with diminishing returns
            progress_factor = 1 - np.exp(-0.3 * (epoch + 1))
            
            self.accuracy = min(0.99, base_accuracy * progress_factor)
            self.precision = min(0.99, base_precision * progress_factor)
            self.recall = min(0.99, base_recall * progress_factor)
            
            # Derive F1-score and AUC from precision and recall
            self.f1_score = 2 * (self.precision * self.recall) / max(0.001, self.precision + self.recall)
            self.auc = (self.accuracy + self.recall) / 2 + 0.05 * np.random.random()  # Approximate AUC
            
            logger.debug(f"Epoch {epoch+1}/{epochs}: accuracy={self.accuracy:.4f}, "
                        f"precision={self.precision:.4f}, recall={self.recall:.4f}, "
                        f"f1={self.f1_score:.4f}, auc={self.auc:.4f}")
        
        self.training_time = time.time() - start_time
        self.trained = True
        
        # Return training metrics
        return {
            "accuracy": self.accuracy,
            "precision": self.precision,
            "recall": self.recall,
            "f1_score": self.f1_score,
            "auc": self.auc,
            "training_time": self.training_time,
            "epochs": epochs
        }
    
    def evaluate(self, data: Dict[str, Any]) -> Dict[str, float]:
        """
        Evaluate the model on the provided data.
        
        Args:
            data: Evaluation data
            
        Returns:
            Dict[str, float]: Evaluation metrics
        """
        if not self.trained:
            raise ValueError("Model must be trained before evaluation")
        
        # Simulate evaluation with slight performance degradation on new data
        eval_accuracy = self.accuracy - 0.05 * np.random.random()
        eval_precision = self.precision - 0.05 * np.random.random()
        eval_recall = self.recall - 0.05 * np.random.random()
        eval_f1 = 2 * (eval_precision * eval_recall) / max(0.001, eval_precision + eval_recall)
        eval_auc = (eval_accuracy + eval_recall) / 2 + 0.05 * np.random.random()
        
        return {
            "accuracy": eval_accuracy,
            "precision": eval_precision,
            "recall": eval_recall,
            "f1_score": eval_f1,
            "auc": eval_auc
        }
    
    def predict(self, data: Dict[str, Any]) -> np.ndarray:
        """
        Generate predictions for the provided data.
        
        Args:
            data: Input data for prediction
            
        Returns:
            np.ndarray: Predicted values (0 for normal, 1 for fraud)
        """
        if not self.trained:
            raise ValueError("Model must be trained before prediction")
        
        # Simulate predictions
        data_size = data.get("size", 100)
        fraud_prob = np.random.random(data_size)
        
        # Adjust predictions based on model precision and recall
        # Higher precision means fewer false positives
        # Higher recall means fewer false negatives
        threshold = 1 - (self.precision * 0.5 + self.recall * 0.5)
        predictions = (fraud_prob > threshold).astype(int)
        
        return predictions
    
    def get_parameters(self) -> Dict[str, Any]:
        """
        Get the model parameters.
        
        Returns:
            Dict[str, Any]: Model parameters
        """
        return self.parameters
    
    def set_parameters(self, parameters: Dict[str, Any]) -> None:
        """
        Set the model parameters.
        
        Args:
            parameters: New model parameters
        """
        self.parameters = parameters


class FinancialDataset:
    """
    Simulated financial dataset for fraud detection.
    
    This class simulates a dataset of financial transactions and associated metadata,
    providing methods for loading, preprocessing, and splitting the data.
    """
    
    def __init__(
        self,
        institution: str,
        size: int = 5000,
        feature_dim: int = 20,
        class_imbalance: float = 0.05,  # 5% fraud cases
        metadata: Dict[str, Any] = None
    ):
        """
        Initialize a new financial dataset.
        
        Args:
            institution: Financial institution that owns the data
            size: Number of transactions in the dataset
            feature_dim: Dimension of transaction features
            class_imbalance: Proportion of fraudulent transactions
            metadata: Additional metadata for the dataset
        """
        self.institution = institution
        self.size = size
        self.feature_dim = feature_dim
        self.class_imbalance = class_imbalance
        self.metadata = metadata or {}
        
        # Generate simulated data
        self.features = np.random.randn(size, feature_dim)
        
        # Generate labels with specified class imbalance
        self.labels = (np.random.random(size) < class_imbalance).astype(int)
        
        # Add creation time to metadata
        self.metadata["creation_time"] = time.time()
        self.metadata["institution"] = institution
        self.metadata["size"] = size
        self.metadata["feature_dim"] = feature_dim
        self.metadata["class_imbalance"] = class_imbalance
        self.metadata["fraud_count"] = int(np.sum(self.labels))
        self.metadata["normal_count"] = size - int(np.sum(self.labels))
    
    def get_data(self) -> Dict[str, Any]:
        """
        Get the dataset as a dictionary.
        
        Returns:
            Dict[str, Any]: Dataset dictionary
        """
        return {
            "features": self.features,
            "labels": self.labels,
            "size": self.size,
            "feature_dim": self.feature_dim,
            "class_imbalance": self.class_imbalance,
            "metadata": self.metadata
        }
    
    def split(self, train_ratio: float = 0.8) -> Tuple[Dict[str, Any], Dict[str, Any]]:
        """
        Split the dataset into training and testing sets.
        
        Args:
            train_ratio: Proportion of data to use for training
            
        Returns:
            Tuple[Dict[str, Any], Dict[str, Any]]: Training and testing datasets
        """
        split_idx = int(self.size * train_ratio)
        
        train_data = {
            "features": self.features[:split_idx],
            "labels": self.labels[:split_idx],
            "size": split_idx,
            "feature_dim": self.feature_dim,
            "class_imbalance": np.mean(self.labels[:split_idx]),
            "metadata": {**self.metadata, "split": "train"}
        }
        
        test_data = {
            "features": self.features[split_idx:],
            "labels": self.labels[split_idx:],
            "size": self.size - split_idx,
            "feature_dim": self.feature_dim,
            "class_imbalance": np.mean(self.labels[split_idx:]),
            "metadata": {**self.metadata, "split": "test"}
        }
        
        return train_data, test_data


class FinancialFederatedNode(FederatedNode):
    """
    Federated node for financial institutions.
    
    This class extends the base FederatedNode with financial-specific
    functionality and institutional policies.
    """
    
    def __init__(
        self,
        institution: str,
        dataset: FinancialDataset,
        model: FraudDetectionModel = None,
        institutional_policies: Dict[str, Any] = None,
        node_id: str = None,
        weaver: AspectWeaver = None,
        metadata: Dict[str, Any] = None
    ):
        """
        Initialize a new financial federated node.
        
        Args:
            institution: Financial institution name
            dataset: Financial dataset
            model: Fraud detection model
            institutional_policies: Institutional policies
            node_id: Unique identifier for the node
            weaver: Aspect weaver
            metadata: Additional metadata
        """
        # Generate node ID if not provided
        if node_id is None:
            node_id = f"financial_{institution.lower().replace(' ', '_')}"
        
        # Initialize base class
        super().__init__(
            node_id=node_id,
            weaver=weaver or AspectWeaver(),
            data=dataset.get_data(),
            model=model or FraudDetectionModel(),
            metadata=metadata or {}
        )
        
        # Set financial-specific attributes
        self.institution = institution
        self.dataset = dataset
        self.institutional_policies = institutional_policies or {}
        
        # Update metadata
        self.metadata.update({
            "institution": institution,
            "data_type": "financial_transactions",
            "data_size": dataset.size,
            "data_format": "numpy_arrays",
            "data_classification": "sensitive_financial",
            "encryption": "AES-256",
            "authentication": "OAuth2",
            "privacy_techniques": ["differential_privacy", "secure_aggregation"],
            "privacy_budget": 1.0,
            "access_protocol": "secure_api",
            "license": "proprietary",
            "provenance": {"source": institution},
            "usage_notes": "For fraud detection only",
            "vocabulary": "FIBO",  # Financial Industry Business Ontology
            "data_region": "US-EAST"
        })
        
        # Register institutional policy aspect if policies are provided
        if institutional_policies:
            institutional_aspect = create_institutional_policy_enforcement_aspect(
                institution_id=institution,
                policies=institutional_policies,
                enforcement_level="strict"  # Financial institutions typically have strict policies
            )
            self.weaver.register_aspect(institutional_aspect)
    
    def train(self, global_model: Any, config: Dict[str, Any]) -> Any:
        """
        Train the local model using the local data.
        
        Args:
            global_model: The global model to start from
            config: Configuration for the training process
            
        Returns:
            Any: The updated local model
        """
        # Create initial context
        context = {
            "global_model": global_model,
            "local_model": self.model,
            "data": self.data,
            "config": config,
            "metadata": self.metadata
        }
        
        # Before training join point
        context = self.execute_with_aspects(
            phase="training",
            event="before_training",
            context=context
        )
        
        # Extract potentially modified model and data
        model = context.get("local_model", self.model)
        data = context.get("data", self.data)
        config = context.get("config", {})
        
        # Actual training
        logger.info(f"Node {self.node_id}: Training local model")
        epochs = config.get("epochs", 10)
        training_metrics = model.train(data, epochs=epochs)
        
        # After training join point
        context.update({
            "local_model": model,
            "training_metrics": training_metrics
        })
        
        context = self.execute_with_aspects(
            phase="training",
            event="after_training",
            context=context
        )
        
        # Update local model
        self.model = context.get("local_model", model)
        
        return self.model


class FinancialFederatedAggregator(FederatedAggregator):
    """
    Federated aggregator for financial fraud detection models.
    
    This class extends the base FederatedAggregator with financial-specific
    functionality and security policies.
    """
    
    def __init__(
        self,
        security_policies: Dict[str, Any] = None,
        weaver: AspectWeaver = None,
        metadata: Dict[str, Any] = None
    ):
        """
        Initialize a new financial federated aggregator.
        
        Args:
            security_policies: Security policies for aggregation
            weaver: Aspect weaver
            metadata: Additional metadata
        """
        # Initialize base class
        super().__init__(
            weaver=weaver or AspectWeaver(),
            metadata=metadata or {}
        )
        
        # Set financial-specific attributes
        self.security_policies = security_policies or {}
        
        # Update metadata
        self.metadata.update({
            "aggregation_type": "financial_fraud_detection",
            "encryption": "AES-256",
            "authentication": "OAuth2",
            "data_format": "numpy_arrays",
            "access_protocol": "secure_api",
            "secure_aggregation": True
        })
        
        # Register security policy aspect if policies are provided
        if security_policies:
            security_aspect = create_security_policy_enforcement_aspect(
                policies=security_policies,
                enforcement_level="error"  # Financial sector typically has strict security requirements
            )
            self.weaver.register_aspect(security_aspect)
    
    def aggregate(
        self, 
        local_models: List[Any], 
        weights: List[float] = None, 
        metadata_list: List[Dict[str, Any]] = None
    ) -> Tuple[Any, Dict[str, Any]]:
        """
        Aggregate local fraud detection models into a global model.
        
        Args:
            local_models: List of local models to aggregate
            weights: Optional weights for each model (defaults to equal weights)
            metadata_list: Optional list of metadata for each model
            
        Returns:
            Tuple[Any, Dict[str, Any]]: The aggregated global model and its provenance metadata
        """
        if weights is None:
            weights = [1.0 / len(local_models)] * len(local_models)
        
        if metadata_list is None:
            metadata_list = [{} for _ in local_models]
        
        # Create initial context
        context = {
            "local_models": local_models,
            "weights": weights,
            "metadata_list": metadata_list,
            "aggregation_method": "secure_weighted_average",
            "metadata": self.metadata
        }
        
        # Before aggregation join point
        context = self.execute_with_aspects(
            phase="aggregation",
            event="before_aggregation",
            context=context
        )
        
        # Extract potentially modified models and weights
        local_models = context.get("local_models", local_models)
        weights = context.get("weights", weights)
        
        # Check if any models were filtered out (e.g., by security aspects)
        if len(local_models) == 0:
            logger.warning("No models left after aspect weaving, cannot aggregate")
            return None, {"error": "No models to aggregate"}
        
        # Normalize weights if needed
        if sum(weights) != 1.0:
            weights = [w / sum(weights) for w in weights]
        
        # Actual aggregation for fraud detection models
        logger.info(f"Aggregating {len(local_models)} fraud detection models")
        
        # For simplicity, we'll create a new model and average parameters
        global_model = FraudDetectionModel(model_type="gradient_boosting")
        
        # Simulate parameter averaging
        aggregated_params = {}
        for i, model in enumerate(local_models):
            params = model.get_parameters()
            weight = weights[i]
            
            for key, value in params.items():
                if key not in aggregated_params:
                    aggregated_params[key] = value * weight
                else:
                    aggregated_params[key] += value * weight
        
        # Set aggregated parameters
        global_model.set_parameters(aggregated_params)
        
        # Simulate metrics as weighted average of local models with a small ensemble bonus
        ensemble_bonus = 0.02  # Small improvement from ensemble effect
        
        global_model.accuracy = min(0.99, sum(model.accuracy * w for model, w in zip(local_models, weights)) + ensemble_bonus)
        global_model.precision = min(0.99, sum(model.precision * w for model, w in zip(local_models, weights)) + ensemble_bonus)
        global_model.recall = min(0.99, sum(model.recall * w for model, w in zip(local_models, weights)) + ensemble_bonus)
        global_model.f1_score = min(0.99, sum(model.f1_score * w for model, w in zip(local_models, weights)) + ensemble_bonus)
        global_model.auc = min(0.99, sum(model.auc * w for model, w in zip(local_models, weights)) + ensemble_bonus)
        
        # Mark as trained
        global_model.trained = True
        
        # After aggregation join point
        context.update({
            "global_model": global_model
        })
        
        context = self.execute_with_aspects(
            phase="aggregation",
            event="after_aggregation",
            context=context
        )
        
        # Extract global model and provenance
        global_model = context.get("global_model", global_model)
        provenance = context.get("provenance", {})
        
        return global_model, provenance


def setup_financial_case_study(
    num_institutions: int = 4,
    dataset_sizes: List[int] = None,
    class_imbalances: List[float] = None,
    institutional_policies: List[Dict[str, Any]] = None,
    security_policies: Dict[str, Any] = None,
    fair_requirements: Dict[str, Any] = None,
    provenance_tracking: bool = True
) -> Tuple[List[FinancialFederatedNode], FinancialFederatedAggregator, FederatedLearningCoordinator]:
    """
    Set up a financial case study with multiple institutions.
    
    Args:
        num_institutions: Number of financial institutions
        dataset_sizes: List of dataset sizes for each institution
        class_imbalances: List of class imbalance ratios for each institution
        institutional_policies: List of institutional policies
        security_policies: Security policies for aggregation
        fair_requirements: FAIR compliance requirements
        provenance_tracking: Whether to enable provenance tracking
        
    Returns:
        Tuple[List[FinancialFederatedNode], FinancialFederatedAggregator, FederatedLearningCoordinator]:
            The federated nodes, aggregator, and coordinator
    """
    # Set default values if not provided
    if dataset_sizes is None:
        dataset_sizes = [5000, 8000, 12000, 7000][:num_institutions]
        # Pad with random sizes if needed
        while len(dataset_sizes) < num_institutions:
            dataset_sizes.append(np.random.randint(3000, 15000))
    
    if class_imbalances is None:
        # Different institutions may have different fraud rates
        class_imbalances = [0.03, 0.05, 0.02, 0.04][:num_institutions]
        # Pad with random imbalances if needed
        while len(class_imbalances) < num_institutions:
            class_imbalances.append(np.random.uniform(0.01, 0.06))
    
    if institutional_policies is None:
        # Create default policies for each institution
        institutional_policies = []
        for i in range(num_institutions):
            policies = {
                "data_governance": {
                    "retention": {"max_age": 180 * 24 * 60 * 60},  # 180 days in seconds
                    "classification": {"allowed": ["internal", "sensitive", "sensitive_financial"]}
                },
                "data_sharing": {
                    "allowed": True,
                    "modes": ["federated", "secure_aggregation", "differential_privacy"]
                },
                "model_sharing": {
                    "allowed": True,
                    "privacy_requirements": {
                        "privacy_technique": "secure_aggregation"
                    }
                }
            }
            institutional_policies.append(policies)
    
    if security_policies is None:
        # Create default security policies
        security_policies = {
            "encryption": "AES-256",
            "authentication": "OAuth2",
            "data_minimization": "secure_aggregation"
        }
    
    if fair_requirements is None:
        # Create default FAIR requirements
        fair_requirements = {
            "required_metadata": [
                "institution", "data_size", "data_format",
                "encryption", "authentication", "license"
            ],
            "recommended_metadata": [
                "data_classification", "privacy_techniques", "access_protocol",
                "provenance", "usage_notes", "vocabulary"
            ],
            "access_protocols": ["secure_api", "federated_query"],
            "standard_formats": ["numpy_arrays", "csv", "parquet", "json"],
            "standard_vocabularies": ["FIBO", "ISO20022", "FIX"]
        }
    
    # Create institutions
    institution_names = [f"Bank_{i+1}" for i in range(num_institutions)]
    
    # Create nodes
    nodes = []
    for i in range(num_institutions):
        # Create dataset
        dataset = FinancialDataset(
            institution=institution_names[i],
            size=dataset_sizes[i % len(dataset_sizes)],
            class_imbalance=class_imbalances[i % len(class_imbalances)]
        )
        
        # Create model
        model = FraudDetectionModel(model_type="gradient_boosting")
        
        # Create node
        node = FinancialFederatedNode(
            institution=institution_names[i],
            dataset=dataset,
            model=model,
            institutional_policies=institutional_policies[i % len(institutional_policies)]
        )
        
        # Register FAIR aspects
        if fair_requirements:
            metadata_aspect = create_metadata_completeness_aspect(
                required_fields=fair_requirements["required_metadata"],
                recommended_fields=fair_requirements["recommended_metadata"]
            )
            node.weaver.register_aspect(metadata_aspect)
            
            accessibility_aspect = create_accessibility_verification_aspect(
                access_protocols=fair_requirements["access_protocols"]
            )
            node.weaver.register_aspect(accessibility_aspect)
            
            interoperability_aspect = create_interoperability_assessment_aspect(
                standard_formats=fair_requirements["standard_formats"],
                standard_vocabularies=fair_requirements["standard_vocabularies"]
            )
            node.weaver.register_aspect(interoperability_aspect)
            
            reusability_aspect = create_reusability_tracking_aspect()
            node.weaver.register_aspect(reusability_aspect)
            
            fair_monitoring_aspect = create_fair_compliance_monitoring_aspect()
            node.weaver.register_aspect(fair_monitoring_aspect)
        
        # Register security aspects
        model_integrity_aspect = create_model_integrity_verification_aspect()
        node.weaver.register_aspect(model_integrity_aspect)
        
        privacy_aspect = create_privacy_preserving_check_aspect(
            required_techniques=["differential_privacy", "secure_aggregation"],
            privacy_budget=3.0
        )
        node.weaver.register_aspect(privacy_aspect)
        
        audit_aspect = create_audit_logging_aspect()
        node.weaver.register_aspect(audit_aspect)
        
        # Register provenance aspects if enabled
        if provenance_tracking:
            provenance_aspect = create_provenance_tracking_aspect()
            node.weaver.register_aspect(provenance_aspect)
        
        nodes.append(node)
    
    # Create aggregator
    aggregator = FinancialFederatedAggregator(
        security_policies=security_policies
    )
    
    # Register security aspects for aggregator
    security_aspect = create_security_policy_enforcement_aspect(
        policies=security_policies
    )
    aggregator.weaver.register_aspect(security_aspect)
    
    # Register provenance aspects for aggregator if enabled
    if provenance_tracking:
        provenance_aspect = create_provenance_tracking_aspect()
        aggregator.weaver.register_aspect(provenance_aspect)
        
        provenance_agg_aspect = create_provenance_aware_aggregation_aspect()
        aggregator.weaver.register_aspect(provenance_agg_aspect)
    
    # Create coordinator
    coordinator = FederatedLearningCoordinator(
        nodes=nodes,
        aggregator=aggregator,
        global_model=FraudDetectionModel(model_type="gradient_boosting"),
        config={"epochs": 15, "current_round": 0}
    )
    
    # Register policy conflict resolution aspect for coordinator
    policy_resolution_aspect = create_policy_conflict_resolution_aspect()
    coordinator.weaver.register_aspect(policy_resolution_aspect)
    
    # Register data sovereignty protection aspect for coordinator
    sovereignty_requirements = {
        "data_location": {"allowed_regions": ["US-EAST", "US-WEST", "EU"]},
        "data_access": {"raw_data_access": False},
        "model_extraction_protection": {"enabled": True}
    }
    sovereignty_aspect = create_data_sovereignty_protection_aspect(
        sovereignty_requirements=sovereignty_requirements
    )
    coordinator.weaver.register_aspect(sovereignty_aspect)
    
    # Register FAIR monitoring aspect for coordinator
    if fair_requirements:
        fair_monitoring_aspect = create_fair_compliance_monitoring_aspect()
        coordinator.weaver.register_aspect(fair_monitoring_aspect)
    
    return nodes, aggregator, coordinator


def run_financial_case_study(
    coordinator: FederatedLearningCoordinator,
    num_rounds: int = 15,
    save_results: bool = True,
    results_dir: str = None
) -> Dict[str, Any]:
    """
    Run the financial case study.
    
    Args:
        coordinator: Federated learning coordinator
        num_rounds: Number of training rounds
        save_results: Whether to save results to disk
        results_dir: Directory to save results
        
    Returns:
        Dict[str, Any]: Results of the case study
    """
    # Create results directory if needed
    if save_results:
        if results_dir is None:
            results_dir = os.path.join(os.getcwd(), "results", "financial_case_study")
        
        os.makedirs(results_dir, exist_ok=True)
    
    # Initialize results tracking
    results = {
        "rounds": [],
        "global_accuracy": [],
        "global_precision": [],
        "global_recall": [],
        "global_f1_score": [],
        "global_auc": [],
        "local_accuracies": [[] for _ in coordinator.nodes],
        "local_precisions": [[] for _ in coordinator.nodes],
        "local_recalls": [[] for _ in coordinator.nodes],
        "local_f1_scores": [[] for _ in coordinator.nodes],
        "local_aucs": [[] for _ in coordinator.nodes],
        "fair_compliance": [],
        "security_issues": [],
        "policy_issues": [],
        "training_times": []
    }
    
    # Run federated learning
    logger.info(f"Starting financial case study with {num_rounds} rounds")
    
    for round_num in range(num_rounds):
        logger.info(f"Round {round_num+1}/{num_rounds}")
        
        # Update round number in config
        coordinator.config["current_round"] = round_num
        
        # Train one round
        start_time = time.time()
        coordinator.train_round()
        round_time = time.time() - start_time
        
        # Collect results
        results["rounds"].append(round_num + 1)
        results["global_accuracy"].append(coordinator.global_model.accuracy)
        results["global_precision"].append(coordinator.global_model.precision)
        results["global_recall"].append(coordinator.global_model.recall)
        results["global_f1_score"].append(coordinator.global_model.f1_score)
        results["global_auc"].append(coordinator.global_model.auc)
        results["training_times"].append(round_time)
        
        # Collect local metrics
        for i, node in enumerate(coordinator.nodes):
            results["local_accuracies"][i].append(node.model.accuracy)
            results["local_precisions"][i].append(node.model.precision)
            results["local_recalls"][i].append(node.model.recall)
            results["local_f1_scores"][i].append(node.model.f1_score)
            results["local_aucs"][i].append(node.model.auc)
        
        # Collect FAIR compliance metrics
        fair_metrics = coordinator.global_metadata.get("fair_metrics", {})
        results["fair_compliance"].append(fair_metrics.get("overall", 0.0))
        
        # Collect security and policy issues
        security_issues = coordinator.global_metadata.get("security_issues", [])
        policy_issues = coordinator.global_metadata.get("policy_issues", [])
        
        results["security_issues"].append(len(security_issues))
        results["policy_issues"].append(len(policy_issues))
        
        logger.info(f"Round {round_num+1} completed: "
                   f"accuracy={coordinator.global_model.accuracy:.4f}, "
                   f"precision={coordinator.global_model.precision:.4f}, "
                   f"recall={coordinator.global_model.recall:.4f}, "
                   f"f1={coordinator.global_model.f1_score:.4f}, "
                   f"auc={coordinator.global_model.auc:.4f}, "
                   f"fair={fair_metrics.get('overall', 0.0):.4f}")
    
    # Save results if requested
    if save_results:
        # Save metrics as CSV
        metrics_df = pd.DataFrame({
            "Round": results["rounds"],
            "Global_Accuracy": results["global_accuracy"],
            "Global_Precision": results["global_precision"],
            "Global_Recall": results["global_recall"],
            "Global_F1_Score": results["global_f1_score"],
            "Global_AUC": results["global_auc"],
            "FAIR_Compliance": results["fair_compliance"],
            "Security_Issues": results["security_issues"],
            "Policy_Issues": results["policy_issues"],
            "Training_Time": results["training_times"]
        })
        
        metrics_path = os.path.join(results_dir, "metrics.csv")
        metrics_df.to_csv(metrics_path, index=False)
        logger.info(f"Saved metrics to {metrics_path}")
        
        # Save local metrics as CSV
        for i, node in enumerate(coordinator.nodes):
            local_df = pd.DataFrame({
                "Round": results["rounds"],
                "Accuracy": results["local_accuracies"][i],
                "Precision": results["local_precisions"][i],
                "Recall": results["local_recalls"][i],
                "F1_Score": results["local_f1_scores"][i],
                "AUC": results["local_aucs"][i]
            })
            
            local_path = os.path.join(results_dir, f"local_metrics_{node.institution}.csv")
            local_df.to_csv(local_path, index=False)
            logger.info(f"Saved local metrics for {node.institution} to {local_path}")
        
        # Generate and save plots
        generate_financial_plots(results, coordinator.nodes, results_dir)
    
    return results


def generate_financial_plots(
    results: Dict[str, Any],
    nodes: List[FinancialFederatedNode],
    output_dir: str
) -> None:
    """
    Generate plots for the financial case study results.
    
    Args:
        results: Results dictionary
        nodes: List of federated nodes
        output_dir: Directory to save plots
    """
    # Set up plot style
    plt.style.use('seaborn-v0_8-whitegrid')
    plt.rcParams['font.family'] = 'serif'
    
    # Plot 1: Global model performance metrics
    plt.figure(figsize=(12, 7))
    plt.plot(results["rounds"], results["global_accuracy"], 'b-', label='Accuracy')
    plt.plot(results["rounds"], results["global_precision"], 'g-', label='Precision')
    plt.plot(results["rounds"], results["global_recall"], 'r-', label='Recall')
    plt.plot(results["rounds"], results["global_f1_score"], 'c-', label='F1 Score')
    plt.plot(results["rounds"], results["global_auc"], 'm-', label='AUC')
    plt.xlabel('Round', fontsize=12)
    plt.ylabel('Score', fontsize=12)
    plt.title('Global Model Performance Metrics', fontsize=14, fontweight='bold')
    plt.legend(fontsize=10)
    plt.grid(True)
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, 'global_performance_metrics.png'), dpi=300)
    plt.close()
    
    # Plot 2: Precision-Recall Comparison
    plt.figure(figsize=(10, 6))
    plt.plot(results["global_recall"], results["global_precision"], 'bo-', linewidth=2)
    
    # Add arrows to show direction of training
    for i in range(1, len(results["rounds"]), max(1, len(results["rounds"]) // 5)):
        plt.annotate('', 
                    xy=(results["global_recall"][i], results["global_precision"][i]),
                    xytext=(results["global_recall"][i-1], results["global_precision"][i-1]),
                    arrowprops=dict(arrowstyle='->', color='red', lw=1.5))
    
    # Add round numbers at specific points
    for i in [0, len(results["rounds"])//2, len(results["rounds"])-1]:
        plt.annotate(f'Round {results["rounds"][i]}', 
                    xy=(results["global_recall"][i], results["global_precision"][i]),
                    xytext=(5, 5), textcoords='offset points',
                    fontsize=9, fontweight='bold')
    
    plt.xlabel('Recall', fontsize=12)
    plt.ylabel('Precision', fontsize=12)
    plt.title('Precision-Recall Curve Evolution', fontsize=14, fontweight='bold')
    plt.grid(True)
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, 'precision_recall_evolution.png'), dpi=300)
    plt.close()
    
    # Plot 3: Local vs. Global F1 Scores
    plt.figure(figsize=(12, 7))
    for i, node in enumerate(nodes):
        plt.plot(results["rounds"], results["local_f1_scores"][i], '--', label=f'{node.institution}')
    plt.plot(results["rounds"], results["global_f1_score"], 'k-', linewidth=2.5, label='Global')
    plt.xlabel('Round', fontsize=12)
    plt.ylabel('F1 Score', fontsize=12)
    plt.title('Local vs. Global F1 Scores', fontsize=14, fontweight='bold')
    plt.legend(fontsize=10)
    plt.grid(True)
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, 'local_vs_global_f1.png'), dpi=300)
    plt.close()
    
    # Plot 4: FAIR Compliance and Security Issues
    fig, ax1 = plt.subplots(figsize=(12, 7))
    
    color = 'tab:blue'
    ax1.set_xlabel('Round', fontsize=12)
    ax1.set_ylabel('FAIR Compliance Score', color=color, fontsize=12)
    ax1.plot(results["rounds"], results["fair_compliance"], color=color, marker='o')
    ax1.tick_params(axis='y', labelcolor=color)
    ax1.axhline(y=0.7, color=color, linestyle='--', alpha=0.7, label='FAIR Threshold (0.7)')
    
    ax2 = ax1.twinx()
    color = 'tab:red'
    ax2.set_ylabel('Number of Issues', color=color, fontsize=12)
    ax2.bar(np.array(results["rounds"]) - 0.2, results["security_issues"], width=0.4, color='tab:orange', label='Security Issues', alpha=0.7)
    ax2.bar(np.array(results["rounds"]) + 0.2, results["policy_issues"], width=0.4, color='tab:red', label='Policy Issues', alpha=0.7)
    ax2.tick_params(axis='y', labelcolor=color)
    
    # Add legend for both axes
    lines1, labels1 = ax1.get_legend_handles_labels()
    lines2, labels2 = ax2.get_legend_handles_labels()
    ax1.legend(lines1 + lines2, labels1 + labels2, loc='upper center', fontsize=10)
    
    plt.title('FAIR Compliance and Security/Policy Issues', fontsize=14, fontweight='bold')
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, 'fair_security_issues.png'), dpi=300)
    plt.close()
    
    # Plot 5: Dataset Size vs. Final Performance
    plt.figure(figsize=(10, 6))
    dataset_sizes = [node.dataset.size for node in nodes]
    final_f1_scores = [f1[-1] for f1 in results["local_f1_scores"]]
    final_aucs = [auc[-1] for auc in results["local_aucs"]]
    
    plt.scatter(dataset_sizes, final_f1_scores, s=100, c='blue', alpha=0.7, label='F1 Score')
    plt.scatter(dataset_sizes, final_aucs, s=100, c='green', alpha=0.7, label='AUC')
    
    for i, node in enumerate(nodes):
        plt.annotate(node.institution, (dataset_sizes[i], final_f1_scores[i]),
                    textcoords="offset points", xytext=(0,10), ha='center')
    
    # Add trend lines
    z_f1 = np.polyfit(dataset_sizes, final_f1_scores, 1)
    p_f1 = np.poly1d(z_f1)
    plt.plot(sorted(dataset_sizes), p_f1(sorted(dataset_sizes)), "b--", alpha=0.7)
    
    z_auc = np.polyfit(dataset_sizes, final_aucs, 1)
    p_auc = np.poly1d(z_auc)
    plt.plot(sorted(dataset_sizes), p_auc(sorted(dataset_sizes)), "g--", alpha=0.7)
    
    plt.xlabel('Dataset Size', fontsize=12)
    plt.ylabel('Final Performance', fontsize=12)
    plt.title('Dataset Size vs. Final Model Performance', fontsize=14, fontweight='bold')
    plt.legend(fontsize=10)
    plt.grid(True)
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, 'size_vs_performance.png'), dpi=300)
    plt.close()
    
    # Plot 6: Class Imbalance vs. Performance
    plt.figure(figsize=(10, 6))
    class_imbalances = [node.dataset.class_imbalance for node in nodes]
    
    plt.scatter(class_imbalances, final_f1_scores, s=100, c='blue', alpha=0.7, label='F1 Score')
    plt.scatter(class_imbalances, final_aucs, s=100, c='green', alpha=0.7, label='AUC')
    
    for i, node in enumerate(nodes):
        plt.annotate(node.institution, (class_imbalances[i], final_f1_scores[i]),
                    textcoords="offset points", xytext=(0,10), ha='center')
    
    # Add trend lines
    z_f1 = np.polyfit(class_imbalances, final_f1_scores, 1)
    p_f1 = np.poly1d(z_f1)
    plt.plot(sorted(class_imbalances), p_f1(sorted(class_imbalances)), "b--", alpha=0.7)
    
    z_auc = np.polyfit(class_imbalances, final_aucs, 1)
    p_auc = np.poly1d(z_auc)
    plt.plot(sorted(class_imbalances), p_auc(sorted(class_imbalances)), "g--", alpha=0.7)
    
    plt.xlabel('Class Imbalance (Fraud Rate)', fontsize=12)
    plt.ylabel('Final Performance', fontsize=12)
    plt.title('Class Imbalance vs. Final Model Performance', fontsize=14, fontweight='bold')
    plt.legend(fontsize=10)
    plt.grid(True)
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, 'imbalance_vs_performance.png'), dpi=300)
    plt.close()


if __name__ == "__main__":
    # Example usage
    nodes, aggregator, coordinator = setup_financial_case_study(
        num_institutions=4,
        dataset_sizes=[5000, 8000, 12000, 7000],
        class_imbalances=[0.03, 0.05, 0.02, 0.04]
    )
    
    results = run_financial_case_study(
        coordinator=coordinator,
        num_rounds=15,
        save_results=True
    )
    
    print("Financial case study completed successfully!")
