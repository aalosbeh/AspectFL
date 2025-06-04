"""
AspectFL Institutional Policy Module

This module implements aspects for enforcing institutional policies and balancing
institutional autonomy with collaborative capabilities in federated learning.
"""

import logging
import time
from typing import Dict, Any, List, Optional, Callable

from aspectfl.core.base import Advice, Pointcut, Aspect

# Configure logging
logger = logging.getLogger(__name__)


class InstitutionalPolicyEnforcement(Advice):
    """
    Advice that enforces institution-specific policies in federated learning workflows.
    
    This advice ensures that institutional requirements for data governance,
    privacy, and security are respected throughout the federated learning process.
    """
    
    def __init__(
        self,
        institution_id: str,
        policies: Dict[str, Any],
        enforcement_level: str = "strict",  # "strict", "flexible", or "advisory"
        name: str = None,
        priority: int = 95  # Very high priority
    ):
        """
        Initialize a new institutional policy enforcement advice.
        
        Args:
            institution_id: Identifier for the institution
            policies: Dictionary of institutional policies to enforce
            enforcement_level: Level of enforcement
            name: Optional name for the advice
            priority: Priority of the advice
        """
        super().__init__(name=name or f"InstitutionalPolicyEnforcement_{institution_id}", priority=priority)
        self.institution_id = institution_id
        self.policies = policies
        self.enforcement_level = enforcement_level
    
    def apply(self, join_point: 'JoinPoint', context: Dict[str, Any]) -> Dict[str, Any]:
        """
        Enforce institutional policies at the given join point.
        
        Args:
            join_point: The join point where the advice is being applied
            context: The execution context
            
        Returns:
            Dict[str, Any]: The potentially modified context
        """
        # Check if this join point is relevant to the institution
        node_id = join_point.context.get("node_id")
        if node_id and not self._is_relevant_to_institution(node_id):
            return context
        
        # Check data governance policies
        if "data_governance" in self.policies:
            self._enforce_data_governance(join_point, context)
        
        # Check data sharing policies
        if "data_sharing" in self.policies:
            self._enforce_data_sharing(join_point, context)
        
        # Check model sharing policies
        if "model_sharing" in self.policies:
            self._enforce_model_sharing(join_point, context)
        
        # Add institutional verification to context
        context["institutional_verified"] = {
            "institution_id": self.institution_id,
            "timestamp": time.time(),
            "policies_enforced": list(self.policies.keys())
        }
        
        return context
    
    def _is_relevant_to_institution(self, node_id: str) -> bool:
        """
        Check if a node is relevant to this institution.
        
        Args:
            node_id: The node ID to check
            
        Returns:
            bool: True if the node is relevant to this institution
        """
        # In a real implementation, this would check if the node belongs to the institution
        # For now, we'll just check if the node ID contains the institution ID
        return self.institution_id in node_id
    
    def _enforce_data_governance(self, join_point: 'JoinPoint', context: Dict[str, Any]) -> None:
        """
        Enforce data governance policies.
        
        Args:
            join_point: The join point where the advice is being applied
            context: The execution context
        """
        data_governance = self.policies["data_governance"]
        
        # Check data retention policy
        if "retention" in data_governance and "data" in context:
            retention_policy = data_governance["retention"]
            metadata = context.get("metadata", {})
            
            if "creation_time" in metadata:
                creation_time = metadata["creation_time"]
                current_time = time.time()
                age = current_time - creation_time
                
                if age > retention_policy["max_age"]:
                    message = f"Data exceeds maximum retention age: {age} > {retention_policy['max_age']}"
                    self._handle_violation(message, context)
        
        # Check data classification policy
        if "classification" in data_governance:
            classification_policy = data_governance["classification"]
            metadata = context.get("metadata", {})
            
            if "classification" in metadata:
                data_class = metadata["classification"]
                allowed_classes = classification_policy["allowed"]
                
                if data_class not in allowed_classes:
                    message = f"Data classification not allowed: {data_class} not in {allowed_classes}"
                    self._handle_violation(message, context)
    
    def _enforce_data_sharing(self, join_point: 'JoinPoint', context: Dict[str, Any]) -> None:
        """
        Enforce data sharing policies.
        
        Args:
            join_point: The join point where the advice is being applied
            context: The execution context
        """
        data_sharing = self.policies["data_sharing"]
        
        # Check if data sharing is allowed
        if not data_sharing.get("allowed", True) and join_point.phase == "training":
            message = "Data sharing not allowed by institutional policy"
            self._handle_violation(message, context)
        
        # Check allowed sharing modes
        if "modes" in data_sharing and "sharing_mode" in context:
            allowed_modes = data_sharing["modes"]
            current_mode = context["sharing_mode"]
            
            if current_mode not in allowed_modes:
                message = f"Data sharing mode not allowed: {current_mode} not in {allowed_modes}"
                self._handle_violation(message, context)
    
    def _enforce_model_sharing(self, join_point: 'JoinPoint', context: Dict[str, Any]) -> None:
        """
        Enforce model sharing policies.
        
        Args:
            join_point: The join point where the advice is being applied
            context: The execution context
        """
        model_sharing = self.policies["model_sharing"]
        
        # Check if model sharing is allowed
        if not model_sharing.get("allowed", True) and join_point.phase == "aggregation":
            message = "Model sharing not allowed by institutional policy"
            self._handle_violation(message, context)
        
        # Check privacy requirements
        if "privacy_requirements" in model_sharing:
            privacy_req = model_sharing["privacy_requirements"]
            metadata = context.get("metadata", {})
            
            if "privacy_technique" in privacy_req:
                required_technique = privacy_req["privacy_technique"]
                actual_technique = metadata.get("privacy_technique")
                
                if not actual_technique:
                    message = f"Required privacy technique missing: {required_technique}"
                    self._handle_violation(message, context)
                elif actual_technique != required_technique:
                    message = f"Privacy technique mismatch: required {required_technique}, got {actual_technique}"
                    self._handle_violation(message, context)
    
    def _handle_violation(self, message: str, context: Dict[str, Any]) -> None:
        """
        Handle a policy violation based on the enforcement level.
        
        Args:
            message: The violation message
            context: The execution context
        """
        if self.enforcement_level == "strict":
            logger.error(f"Institutional policy violation ({self.institution_id}): {message}")
            raise InstitutionalPolicyError(f"Institutional policy violation: {message}")
        elif self.enforcement_level == "flexible":
            logger.warning(f"Institutional policy violation ({self.institution_id}): {message}")
            # Add to policy issues in context
            policy_issues = context.get("policy_issues", [])
            policy_issues.append({
                "institution_id": self.institution_id,
                "message": message,
                "timestamp": time.time(),
                "severity": "high"
            })
            context["policy_issues"] = policy_issues
        else:  # advisory
            logger.info(f"Institutional policy advisory ({self.institution_id}): {message}")
            # Add to policy issues in context
            policy_issues = context.get("policy_issues", [])
            policy_issues.append({
                "institution_id": self.institution_id,
                "message": message,
                "timestamp": time.time(),
                "severity": "low"
            })
            context["policy_issues"] = policy_issues


class PolicyConflictResolution(Advice):
    """
    Advice that resolves conflicts between institutional policies in federated learning.
    
    This advice identifies and resolves conflicts between policies from different
    institutions to enable effective collaboration while respecting institutional autonomy.
    """
    
    def __init__(
        self,
        resolution_strategy: str = "most_restrictive",  # "most_restrictive", "least_restrictive", or "consensus"
        name: str = None,
        priority: int = 85  # High priority, but below institutional policy enforcement
    ):
        """
        Initialize a new policy conflict resolution advice.
        
        Args:
            resolution_strategy: Strategy for resolving policy conflicts
            name: Optional name for the advice
            priority: Priority of the advice
        """
        super().__init__(name=name or "PolicyConflictResolution", priority=priority)
        self.resolution_strategy = resolution_strategy
    
    def apply(self, join_point: 'JoinPoint', context: Dict[str, Any]) -> Dict[str, Any]:
        """
        Resolve policy conflicts at the given join point.
        
        Args:
            join_point: The join point where the advice is being applied
            context: The execution context
            
        Returns:
            Dict[str, Any]: The potentially modified context
        """
        # Extract policy issues from context
        policy_issues = context.get("policy_issues", [])
        
        if not policy_issues:
            return context
        
        # Group issues by institution
        issues_by_institution = {}
        for issue in policy_issues:
            institution_id = issue.get("institution_id", "unknown")
            if institution_id not in issues_by_institution:
                issues_by_institution[institution_id] = []
            issues_by_institution[institution_id].append(issue)
        
        # Resolve conflicts based on strategy
        if self.resolution_strategy == "most_restrictive":
            # Keep all issues (most restrictive approach)
            resolved_issues = policy_issues
        elif self.resolution_strategy == "least_restrictive":
            # Keep only the most severe issue per institution (least restrictive approach)
            resolved_issues = []
            for institution_id, issues in issues_by_institution.items():
                if issues:
                    # Sort by severity and keep the most severe
                    sorted_issues = sorted(issues, key=lambda x: self._severity_to_value(x.get("severity", "low")), reverse=True)
                    resolved_issues.append(sorted_issues[0])
        else:  # consensus
            # Keep issues that affect multiple institutions
            issue_counts = {}
            for issue in policy_issues:
                key = issue.get("message", "")
                issue_counts[key] = issue_counts.get(key, 0) + 1
            
            resolved_issues = [issue for issue in policy_issues if issue_counts.get(issue.get("message", ""), 0) > 1]
        
        # Update context with resolved issues
        context["policy_issues"] = resolved_issues
        context["policy_resolution"] = {
            "strategy": self.resolution_strategy,
            "original_count": len(policy_issues),
            "resolved_count": len(resolved_issues),
            "timestamp": time.time()
        }
        
        return context
    
    def _severity_to_value(self, severity: str) -> int:
        """
        Convert severity string to numeric value for comparison.
        
        Args:
            severity: Severity string ("low", "medium", "high", "critical")
            
        Returns:
            int: Numeric value representing severity
        """
        severity_map = {
            "low": 1,
            "medium": 2,
            "high": 3,
            "critical": 4
        }
        return severity_map.get(severity.lower(), 0)


class DataSovereigntyProtection(Advice):
    """
    Advice that protects data sovereignty in federated learning workflows.
    
    This advice ensures that data ownership and control are maintained
    throughout the federated learning process, even when models are shared.
    """
    
    def __init__(
        self,
        sovereignty_requirements: Dict[str, Any],
        name: str = None,
        priority: int = 90  # High priority
    ):
        """
        Initialize a new data sovereignty protection advice.
        
        Args:
            sovereignty_requirements: Requirements for data sovereignty
            name: Optional name for the advice
            priority: Priority of the advice
        """
        super().__init__(name=name or "DataSovereigntyProtection", priority=priority)
        self.sovereignty_requirements = sovereignty_requirements
    
    def apply(self, join_point: 'JoinPoint', context: Dict[str, Any]) -> Dict[str, Any]:
        """
        Protect data sovereignty at the given join point.
        
        Args:
            join_point: The join point where the advice is being applied
            context: The execution context
            
        Returns:
            Dict[str, Any]: The potentially modified context
        """
        # Check data location requirements
        if "data_location" in self.sovereignty_requirements:
            self._enforce_data_location(join_point, context)
        
        # Check data access requirements
        if "data_access" in self.sovereignty_requirements:
            self._enforce_data_access(join_point, context)
        
        # Check model extraction protection
        if "model_extraction_protection" in self.sovereignty_requirements:
            self._enforce_model_extraction_protection(join_point, context)
        
        # Add sovereignty verification to context
        context["sovereignty_verified"] = {
            "timestamp": time.time(),
            "requirements_enforced": list(self.sovereignty_requirements.keys())
        }
        
        return context
    
    def _enforce_data_location(self, join_point: 'JoinPoint', context: Dict[str, Any]) -> None:
        """
        Enforce data location requirements.
        
        Args:
            join_point: The join point where the advice is being applied
            context: The execution context
        """
        location_req = self.sovereignty_requirements["data_location"]
        metadata = context.get("metadata", {})
        
        if "allowed_regions" in location_req:
            allowed_regions = location_req["allowed_regions"]
            current_region = metadata.get("data_region")
            
            if not current_region:
                logger.warning("Data region not specified in metadata")
            elif current_region not in allowed_regions:
                message = f"Data location not allowed: {current_region} not in {allowed_regions}"
                logger.error(message)
                raise DataSovereigntyError(message)
    
    def _enforce_data_access(self, join_point: 'JoinPoint', context: Dict[str, Any]) -> None:
        """
        Enforce data access requirements.
        
        Args:
            join_point: The join point where the advice is being applied
            context: The execution context
        """
        access_req = self.sovereignty_requirements["data_access"]
        
        if "raw_data_access" in access_req and not access_req["raw_data_access"]:
            # Check if this operation would expose raw data
            if join_point.phase == "training" and "data" in context:
                # Ensure data is not directly exposed
                if "exposed_data" in context:
                    message = "Raw data access not allowed by sovereignty requirements"
                    logger.error(message)
                    raise DataSovereigntyError(message)
    
    def _enforce_model_extraction_protection(self, join_point: 'JoinPoint', context: Dict[str, Any]) -> None:
        """
        Enforce model extraction protection.
        
        Args:
            join_point: The join point where the advice is being applied
            context: The execution context
        """
        protection_req = self.sovereignty_requirements["model_extraction_protection"]
        
        if protection_req.get("enabled", False):
            # Check if model is being shared
            if join_point.phase == "aggregation" and "local_models" in context:
                # Ensure models have extraction protection
                metadata_list = context.get("metadata_list", [])
                for i, metadata in enumerate(metadata_list):
                    if not metadata.get("extraction_protection"):
                        message = f"Model {i} lacks required extraction protection"
                        logger.error(message)
                        raise DataSovereigntyError(message)


class InstitutionalPolicyError(Exception):
    """Exception raised for institutional policy violations."""
    pass


class DataSovereigntyError(Exception):
    """Exception raised for data sovereignty violations."""
    pass


# Pre-defined aspects for institutional policy scenarios

def create_institutional_policy_enforcement_aspect(
    institution_id: str,
    policies: Dict[str, Any],
    enforcement_level: str = "strict",
    phase_pattern: str = "*",
    event_pattern: str = "before_*"  # Enforce policies before operations
) -> Aspect:
    """
    Create an aspect for enforcing institutional policies.
    
    Args:
        institution_id: Identifier for the institution
        policies: Dictionary of institutional policies to enforce
        enforcement_level: Level of enforcement
        phase_pattern: Pattern to match the phase
        event_pattern: Pattern to match the event
        
    Returns:
        Aspect: The created aspect
    """
    advice = InstitutionalPolicyEnforcement(
        institution_id=institution_id,
        policies=policies,
        enforcement_level=enforcement_level
    )
    
    pointcut = Pointcut(
        phase_pattern=phase_pattern,
        event_pattern=event_pattern
    )
    
    return Aspect(
        pointcut=pointcut,
        advice=advice,
        name=f"InstitutionalPolicyEnforcementAspect_{institution_id}"
    )


def create_policy_conflict_resolution_aspect(
    resolution_strategy: str = "most_restrictive",
    phase_pattern: str = "*",
    event_pattern: str = "before_*"  # Resolve conflicts before operations
) -> Aspect:
    """
    Create an aspect for resolving policy conflicts.
    
    Args:
        resolution_strategy: Strategy for resolving policy conflicts
        phase_pattern: Pattern to match the phase
        event_pattern: Pattern to match the event
        
    Returns:
        Aspect: The created aspect
    """
    advice = PolicyConflictResolution(
        resolution_strategy=resolution_strategy
    )
    
    pointcut = Pointcut(
        phase_pattern=phase_pattern,
        event_pattern=event_pattern
    )
    
    return Aspect(
        pointcut=pointcut,
        advice=advice,
        name="PolicyConflictResolutionAspect"
    )


def create_data_sovereignty_protection_aspect(
    sovereignty_requirements: Dict[str, Any],
    phase_pattern: str = "*",
    event_pattern: str = "before_*"  # Protect sovereignty before operations
) -> Aspect:
    """
    Create an aspect for protecting data sovereignty.
    
    Args:
        sovereignty_requirements: Requirements for data sovereignty
        phase_pattern: Pattern to match the phase
        event_pattern: Pattern to match the event
        
    Returns:
        Aspect: The created aspect
    """
    advice = DataSovereigntyProtection(
        sovereignty_requirements=sovereignty_requirements
    )
    
    pointcut = Pointcut(
        phase_pattern=phase_pattern,
        event_pattern=event_pattern
    )
    
    return Aspect(
        pointcut=pointcut,
        advice=advice,
        name="DataSovereigntyProtectionAspect"
    )
