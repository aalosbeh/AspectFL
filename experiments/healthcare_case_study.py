"""
AspectFL Experiments Module - Healthcare Case Study

This module implements a real-world case study for the AspectFL framework
in the healthcare domain, focusing on collaborative medical image analysis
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


class HealthcareModel:
    """
    Simulated healthcare model for medical image analysis.
    
    This class simulates a machine learning model for medical image analysis,
    providing methods for training, evaluation, and prediction.
    """
    
    def __init__(self, model_type: str = "cnn", parameters: Dict[str, Any] = None):
        """
        Initialize a new healthcare model.
        
        Args:
            model_type: Type of model to simulate
            parameters: Model parameters
        """
        self.model_type = model_type
        self.parameters = parameters or {}
        self.trained = False
        self.accuracy = 0.0
        self.f1_score = 0.0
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
        
        # Simulate different convergence rates based on data size
        data_size = data.get("size", 1000)
        base_accuracy = 0.7 + 0.2 * (data_size / 10000)  # Max accuracy of 0.9
        
        # Simulate training progress
        for epoch in range(epochs):
            # Simulate accuracy improvement with diminishing returns
            self.accuracy = base_accuracy * (1 - np.exp(-0.3 * (epoch + 1)))
            
            # Simulate F1-score as slightly lower than accuracy
            self.f1_score = self.accuracy - 0.05 * np.random.random()
            
            logger.debug(f"Epoch {epoch+1}/{epochs}: accuracy={self.accuracy:.4f}, f1={self.f1_score:.4f}")
        
        self.training_time = time.time() - start_time
        self.trained = True
        
        # Return training metrics
        return {
            "accuracy": self.accuracy,
            "f1_score": self.f1_score,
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
        eval_f1_score = self.f1_score - 0.05 * np.random.random()
        
        return {
            "accuracy": eval_accuracy,
            "f1_score": eval_f1_score
        }
    
    def predict(self, data: Dict[str, Any]) -> np.ndarray:
        """
        Generate predictions for the provided data.
        
        Args:
            data: Input data for prediction
            
        Returns:
            np.ndarray: Predicted values
        """
        if not self.trained:
            raise ValueError("Model must be trained before prediction")
        
        # Simulate predictions
        data_size = data.get("size", 100)
        predictions = np.random.random(data_size)
        
        # Adjust predictions based on model accuracy
        predictions = (predictions > (1 - self.accuracy)).astype(int)
        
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


class HealthcareDataset:
    """
    Simulated healthcare dataset for medical image analysis.
    
    This class simulates a dataset of medical images and associated metadata,
    providing methods for loading, preprocessing, and splitting the data.
    """
    
    def __init__(
        self,
        institution: str,
        modality: str = "mri",
        size: int = 1000,
        feature_dim: int = 10,
        class_balance: float = 0.5,
        metadata: Dict[str, Any] = None
    ):
        """
        Initialize a new healthcare dataset.
        
        Args:
            institution: Institution that owns the data
            modality: Imaging modality (e.g., "mri", "ct", "xray")
            size: Number of samples in the dataset
            feature_dim: Dimension of features
            class_balance: Proportion of positive samples
            metadata: Additional metadata for the dataset
        """
        self.institution = institution
        self.modality = modality
        self.size = size
        self.feature_dim = feature_dim
        self.class_balance = class_balance
        self.metadata = metadata or {}
        
        # Generate simulated data
        self.features = np.random.randn(size, feature_dim)
        self.labels = (np.random.random(size) < class_balance).astype(int)
        
        # Add creation time to metadata
        self.metadata["creation_time"] = time.time()
        self.metadata["institution"] = institution
        self.metadata["modality"] = modality
        self.metadata["size"] = size
        self.metadata["feature_dim"] = feature_dim
        self.metadata["class_balance"] = class_balance
    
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
            "metadata": {**self.metadata, "split": "train"}
        }
        
        test_data = {
            "features": self.features[split_idx:],
            "labels": self.labels[split_idx:],
            "size": self.size - split_idx,
            "feature_dim": self.feature_dim,
            "metadata": {**self.metadata, "split": "test"}
        }
        
        return train_data, test_data


class HealthcareFederatedNode(FederatedNode):
    """
    Federated node for healthcare institutions.
    
    This class extends the base FederatedNode with healthcare-specific
    functionality and institutional policies.
    """
    
    def __init__(
        self,
        institution: str,
        dataset: HealthcareDataset,
        model: HealthcareModel = None,
        institutional_policies: Dict[str, Any] = None,
        node_id: str = None,
        weaver: AspectWeaver = None,
        metadata: Dict[str, Any] = None
    ):
        """
        Initialize a new healthcare federated node.
        
        Args:
            institution: Institution name
            dataset: Healthcare dataset
            model: Healthcare model
            institutional_policies: Institutional policies
            node_id: Unique identifier for the node
            weaver: Aspect weaver
            metadata: Additional metadata
        """
        # Generate node ID if not provided
        if node_id is None:
            node_id = f"healthcare_{institution.lower().replace(' ', '_')}"
        
        # Initialize base class
        super().__init__(
            node_id=node_id,
            weaver=weaver or AspectWeaver(),
            data=dataset.get_data(),
            model=model or HealthcareModel(),
            metadata=metadata or {}
        )
        
        # Set healthcare-specific attributes
        self.institution = institution
        self.dataset = dataset
        self.institutional_policies = institutional_policies or {}
        
        # Update metadata
        self.metadata.update({
            "institution": institution,
            "data_type": "healthcare",
            "modality": dataset.modality,
            "data_size": dataset.size,
            "data_format": "numpy_arrays",
            "data_classification": "sensitive_medical",
            "encryption": "AES-256",
            "authentication": "OAuth2",
            "privacy_techniques": ["differential_privacy"],
            "privacy_budget": 1.0,
            "access_protocol": "secure_api",
            "license": "research_only",
            "provenance": {"source": institution},
            "usage_notes": "For medical research only",
            "vocabulary": "SNOMED-CT",
            "data_region": "US-EAST"
        })
        
        # Register institutional policy aspect if policies are provided
        if institutional_policies:
            institutional_aspect = create_institutional_policy_enforcement_aspect(
                institution_id=institution,
                policies=institutional_policies,
                enforcement_level="flexible"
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


class HealthcareFederatedAggregator(FederatedAggregator):
    """
    Federated aggregator for healthcare models.
    
    This class extends the base FederatedAggregator with healthcare-specific
    functionality and security policies.
    """
    
    def __init__(
        self,
        security_policies: Dict[str, Any] = None,
        weaver: AspectWeaver = None,
        metadata: Dict[str, Any] = None
    ):
        """
        Initialize a new healthcare federated aggregator.
        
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
        
        # Set healthcare-specific attributes
        self.security_policies = security_policies or {}
        
        # Update metadata
        self.metadata.update({
            "aggregation_type": "healthcare",
            "encryption": "AES-256",
            "authentication": "OAuth2",
            "data_format": "numpy_arrays",
            "access_protocol": "secure_api"
        })
        
        # Register security policy aspect if policies are provided
        if security_policies:
            security_aspect = create_security_policy_enforcement_aspect(
                policies=security_policies,
                enforcement_level="warning"
            )
            self.weaver.register_aspect(security_aspect)
    
    def aggregate(
        self, 
        local_models: List[Any], 
        weights: List[float] = None, 
        metadata_list: List[Dict[str, Any]] = None
    ) -> Tuple[Any, Dict[str, Any]]:
        """
        Aggregate local healthcare models into a global model.
        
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
            "aggregation_method": "weighted_average",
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
        
        # Actual aggregation for healthcare models
        logger.info(f"Aggregating {len(local_models)} healthcare models")
        
        # For simplicity, we'll create a new model and average parameters
        global_model = HealthcareModel(model_type="cnn")
        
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
        
        # Simulate accuracy as weighted average of local models
        accuracies = [model.accuracy for model in local_models]
        global_model.accuracy = sum(a * w for a, w in zip(accuracies, weights))
        
        # Simulate F1-score as slightly lower than accuracy
        global_model.f1_score = global_model.accuracy - 0.02
        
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


def setup_healthcare_case_study(
    num_institutions: int = 3,
    dataset_sizes: List[int] = None,
    modalities: List[str] = None,
    institutional_policies: List[Dict[str, Any]] = None,
    security_policies: Dict[str, Any] = None,
    fair_requirements: Dict[str, Any] = None,
    provenance_tracking: bool = True
) -> Tuple[List[HealthcareFederatedNode], HealthcareFederatedAggregator, FederatedLearningCoordinator]:
    """
    Set up a healthcare case study with multiple institutions.
    
    Args:
        num_institutions: Number of healthcare institutions
        dataset_sizes: List of dataset sizes for each institution
        modalities: List of imaging modalities for each institution
        institutional_policies: List of institutional policies
        security_policies: Security policies for aggregation
        fair_requirements: FAIR compliance requirements
        provenance_tracking: Whether to enable provenance tracking
        
    Returns:
        Tuple[List[HealthcareFederatedNode], HealthcareFederatedAggregator, FederatedLearningCoordinator]:
            The federated nodes, aggregator, and coordinator
    """
    # Set default values if not provided
    if dataset_sizes is None:
        dataset_sizes = [1000, 1500, 2000][:num_institutions]
        # Pad with random sizes if needed
        while len(dataset_sizes) < num_institutions:
            dataset_sizes.append(np.random.randint(500, 3000))
    
    if modalities is None:
        modalities = ["mri", "ct", "xray", "ultrasound", "pet"]
        # Ensure we have enough modalities
        while len(modalities) < num_institutions:
            modalities.append(np.random.choice(["mri", "ct", "xray", "ultrasound", "pet"]))
    
    if institutional_policies is None:
        # Create default policies for each institution
        institutional_policies = []
        for i in range(num_institutions):
            policies = {
                "data_governance": {
                    "retention": {"max_age": 365 * 24 * 60 * 60},  # 1 year in seconds
                    "classification": {"allowed": ["public", "internal", "sensitive", "sensitive_medical"]}
                },
                "data_sharing": {
                    "allowed": True,
                    "modes": ["federated", "aggregated", "differential_privacy"]
                },
                "model_sharing": {
                    "allowed": True,
                    "privacy_requirements": {
                        "privacy_technique": "differential_privacy"
                    }
                }
            }
            institutional_policies.append(policies)
    
    if security_policies is None:
        # Create default security policies
        security_policies = {
            "encryption": "AES-256",
            "authentication": "OAuth2",
            "data_minimization": "differential_privacy"
        }
    
    if fair_requirements is None:
        # Create default FAIR requirements
        fair_requirements = {
            "required_metadata": [
                "institution", "modality", "data_size", "data_format",
                "encryption", "authentication", "license"
            ],
            "recommended_metadata": [
                "data_classification", "privacy_techniques", "access_protocol",
                "provenance", "usage_notes", "vocabulary"
            ],
            "access_protocols": ["secure_api", "federated_query"],
            "standard_formats": ["numpy_arrays", "dicom", "nifti", "csv"],
            "standard_vocabularies": ["SNOMED-CT", "LOINC", "RadLex"]
        }
    
    # Create institutions
    institution_names = [f"Hospital_{i+1}" for i in range(num_institutions)]
    
    # Create nodes
    nodes = []
    for i in range(num_institutions):
        # Create dataset
        dataset = HealthcareDataset(
            institution=institution_names[i],
            modality=modalities[i % len(modalities)],
            size=dataset_sizes[i % len(dataset_sizes)]
        )
        
        # Create model
        model = HealthcareModel(model_type="cnn")
        
        # Create node
        node = HealthcareFederatedNode(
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
            required_techniques=["differential_privacy"],
            privacy_budget=5.0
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
    aggregator = HealthcareFederatedAggregator(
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
        global_model=HealthcareModel(model_type="cnn"),
        config={"epochs": 10, "current_round": 0}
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


def run_healthcare_case_study(
    coordinator: FederatedLearningCoordinator,
    num_rounds: int = 10,
    save_results: bool = True,
    results_dir: str = None
) -> Dict[str, Any]:
    """
    Run the healthcare case study.
    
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
            results_dir = os.path.join(os.getcwd(), "results", "healthcare_case_study")
        
        os.makedirs(results_dir, exist_ok=True)
    
    # Initialize results tracking
    results = {
        "rounds": [],
        "global_accuracy": [],
        "global_f1_score": [],
        "local_accuracies": [[] for _ in coordinator.nodes],
        "local_f1_scores": [[] for _ in coordinator.nodes],
        "fair_compliance": [],
        "security_issues": [],
        "policy_issues": [],
        "training_times": []
    }
    
    # Run federated learning
    logger.info(f"Starting healthcare case study with {num_rounds} rounds")
    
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
        results["global_f1_score"].append(coordinator.global_model.f1_score)
        results["training_times"].append(round_time)
        
        # Collect local metrics
        for i, node in enumerate(coordinator.nodes):
            results["local_accuracies"][i].append(node.model.accuracy)
            results["local_f1_scores"][i].append(node.model.f1_score)
        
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
                   f"f1={coordinator.global_model.f1_score:.4f}, "
                   f"fair={fair_metrics.get('overall', 0.0):.4f}, "
                   f"security_issues={len(security_issues)}, "
                   f"policy_issues={len(policy_issues)}")
    
    # Save results if requested
    if save_results:
        # Save metrics as CSV
        metrics_df = pd.DataFrame({
            "Round": results["rounds"],
            "Global_Accuracy": results["global_accuracy"],
            "Global_F1_Score": results["global_f1_score"],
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
                "F1_Score": results["local_f1_scores"][i]
            })
            
            local_path = os.path.join(results_dir, f"local_metrics_{node.institution}.csv")
            local_df.to_csv(local_path, index=False)
            logger.info(f"Saved local metrics for {node.institution} to {local_path}")
        
        # Generate and save plots
        generate_healthcare_plots(results, coordinator.nodes, results_dir)
    
    return results


def generate_healthcare_plots(
    results: Dict[str, Any],
    nodes: List[HealthcareFederatedNode],
    output_dir: str
) -> None:
    """
    Generate plots for the healthcare case study results.
    
    Args:
        results: Results dictionary
        nodes: List of federated nodes
        output_dir: Directory to save plots
    """
    # Set up plot style
    plt.style.use('seaborn-v0_8-whitegrid')
    plt.rcParams['font.family'] = 'serif'
    
    # Plot 1: Global model performance
    plt.figure(figsize=(10, 6))
    plt.plot(results["rounds"], results["global_accuracy"], 'b-', label='Accuracy')
    plt.plot(results["rounds"], results["global_f1_score"], 'r-', label='F1 Score')
    plt.xlabel('Round')
    plt.ylabel('Score')
    plt.title('Global Model Performance')
    plt.legend()
    plt.grid(True)
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, 'global_performance.png'), dpi=300)
    plt.close()
    
    # Plot 2: Local vs. Global accuracy
    plt.figure(figsize=(10, 6))
    for i, node in enumerate(nodes):
        plt.plot(results["rounds"], results["local_accuracies"][i], '--', label=f'{node.institution}')
    plt.plot(results["rounds"], results["global_accuracy"], 'k-', linewidth=2, label='Global')
    plt.xlabel('Round')
    plt.ylabel('Accuracy')
    plt.title('Local vs. Global Model Accuracy')
    plt.legend()
    plt.grid(True)
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, 'local_vs_global.png'), dpi=300)
    plt.close()
    
    # Plot 3: FAIR compliance over rounds
    plt.figure(figsize=(10, 6))
    plt.plot(results["rounds"], results["fair_compliance"], 'g-', marker='o')
    plt.axhline(y=0.7, color='r', linestyle='--', label='Threshold (0.7)')
    plt.xlabel('Round')
    plt.ylabel('FAIR Compliance Score')
    plt.title('FAIR Compliance Over Training Rounds')
    plt.legend()
    plt.grid(True)
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, 'fair_compliance.png'), dpi=300)
    plt.close()
    
    # Plot 4: Security and Policy Issues
    plt.figure(figsize=(10, 6))
    plt.bar(np.array(results["rounds"]) - 0.2, results["security_issues"], width=0.4, label='Security Issues', color='orange')
    plt.bar(np.array(results["rounds"]) + 0.2, results["policy_issues"], width=0.4, label='Policy Issues', color='purple')
    plt.xlabel('Round')
    plt.ylabel('Number of Issues')
    plt.title('Security and Policy Issues by Round')
    plt.legend()
    plt.grid(True, axis='y')
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, 'security_policy_issues.png'), dpi=300)
    plt.close()
    
    # Plot 5: Training Time per Round
    plt.figure(figsize=(10, 6))
    plt.bar(results["rounds"], results["training_times"], color='teal')
    plt.xlabel('Round')
    plt.ylabel('Training Time (seconds)')
    plt.title('Training Time per Round')
    plt.grid(True, axis='y')
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, 'training_time.png'), dpi=300)
    plt.close()
    
    # Plot 6: Dataset Size vs. Final Accuracy
    plt.figure(figsize=(10, 6))
    dataset_sizes = [node.dataset.size for node in nodes]
    final_accuracies = [acc[-1] for acc in results["local_accuracies"]]
    
    plt.scatter(dataset_sizes, final_accuracies, s=100, c='blue', alpha=0.7)
    for i, node in enumerate(nodes):
        plt.annotate(node.institution, (dataset_sizes[i], final_accuracies[i]),
                    textcoords="offset points", xytext=(0,10), ha='center')
    
    # Add trend line
    z = np.polyfit(dataset_sizes, final_accuracies, 1)
    p = np.poly1d(z)
    plt.plot(sorted(dataset_sizes), p(sorted(dataset_sizes)), "r--", alpha=0.7)
    
    plt.xlabel('Dataset Size')
    plt.ylabel('Final Accuracy')
    plt.title('Dataset Size vs. Final Model Accuracy')
    plt.grid(True)
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, 'size_vs_accuracy.png'), dpi=300)
    plt.close()


if __name__ == "__main__":
    # Example usage
    nodes, aggregator, coordinator = setup_healthcare_case_study(
        num_institutions=3,
        dataset_sizes=[1000, 2000, 1500],
        modalities=["mri", "ct", "xray"]
    )
    
    results = run_healthcare_case_study(
        coordinator=coordinator,
        num_rounds=10,
        save_results=True
    )
    
    print("Healthcare case study completed successfully!")
