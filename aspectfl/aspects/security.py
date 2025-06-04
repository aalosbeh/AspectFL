"""
AspectFL Security Aspects

This module implements aspects for enforcing security policies and monitoring
security compliance in federated learning workflows.
"""

import logging
import time
import hashlib
import json
from typing import Dict, Any, List, Optional, Callable

from aspectfl.core.base import Advice, Pointcut, Aspect

# Configure logging
logger = logging.getLogger(__name__)


class SecurityPolicyEnforcement(Advice):
    """
    Advice that enforces security policies in federated learning workflows.
    
    This advice verifies that security requirements are met and can block
    operations that violate security policies.
    """
    
    def __init__(
        self,
        policies: Dict[str, Any],
        enforcement_level: str = "warning",  # "warning", "error", or "block"
        name: str = None,
        priority: int = 100  # High priority for security
    ):
        """
        Initialize a new security policy enforcement advice.
        
        Args:
            policies: Dictionary of security policies to enforce
            enforcement_level: Level of enforcement ("warning", "error", or "block")
            name: Optional name for the advice
            priority: Priority of the advice
        """
        super().__init__(name=name or "SecurityPolicyEnforcement", priority=priority)
        self.policies = policies
        self.enforcement_level = enforcement_level
    
    def apply(self, join_point: 'JoinPoint', context: Dict[str, Any]) -> Dict[str, Any]:
        """
        Enforce security policies at the given join point.
        
        Args:
            join_point: The join point where the advice is being applied
            context: The execution context
            
        Returns:
            Dict[str, Any]: The potentially modified context
        """
        # Extract metadata and context information
        metadata = context.get("metadata", {})
        if not metadata and hasattr(join_point, "metadata"):
            metadata = join_point.metadata
        
        # Check encryption policy
        if "encryption" in self.policies:
            required_encryption = self.policies["encryption"]
            actual_encryption = metadata.get("encryption")
            
            if not actual_encryption:
                message = "No encryption specified in metadata"
                self._handle_violation(message, context)
            elif actual_encryption != required_encryption:
                message = f"Encryption mismatch: required {required_encryption}, got {actual_encryption}"
                self._handle_violation(message, context)
        
        # Check authentication policy
        if "authentication" in self.policies:
            required_auth = self.policies["authentication"]
            actual_auth = metadata.get("authentication")
            
            if not actual_auth:
                message = "No authentication specified in metadata"
                self._handle_violation(message, context)
            elif actual_auth != required_auth:
                message = f"Authentication mismatch: required {required_auth}, got {actual_auth}"
                self._handle_violation(message, context)
        
        # Check data minimization policy
        if "data_minimization" in self.policies and "data" in context:
            required_minimization = self.policies["data_minimization"]
            # Implementation would depend on the specific data minimization technique
            # For now, just check if it's specified in metadata
            if not metadata.get("data_minimization"):
                message = "No data minimization technique specified in metadata"
                self._handle_violation(message, context)
        
        # Add security verification timestamp
        context["security_verified"] = time.time()
        
        return context
    
    def _handle_violation(self, message: str, context: Dict[str, Any]) -> None:
        """
        Handle a security policy violation.
        
        Args:
            message: The violation message
            context: The execution context
        """
        if self.enforcement_level == "warning":
            logger.warning(f"Security policy violation: {message}")
            # Add to security issues in context
            security_issues = context.get("security_issues", [])
            security_issues.append({
                "type": "policy_violation",
                "message": message,
                "timestamp": time.time()
            })
            context["security_issues"] = security_issues
        elif self.enforcement_level == "error":
            logger.error(f"Security policy violation: {message}")
            # Add to security issues in context
            security_issues = context.get("security_issues", [])
            security_issues.append({
                "type": "policy_violation",
                "message": message,
                "timestamp": time.time(),
                "severity": "error"
            })
            context["security_issues"] = security_issues
        elif self.enforcement_level == "block":
            raise SecurityError(f"Security policy violation: {message}")


class ModelIntegrityVerification(Advice):
    """
    Advice that verifies the integrity of models in federated learning workflows.
    
    This advice checks for model tampering, poisoning attempts, and ensures
    that models meet integrity requirements.
    """
    
    def __init__(
        self,
        verification_function: Callable[[Any], bool] = None,
        hash_verification: bool = True,
        name: str = None,
        priority: int = 90  # High priority for security
    ):
        """
        Initialize a new model integrity verification advice.
        
        Args:
            verification_function: Custom function to verify model integrity
            hash_verification: Whether to verify model hash
            name: Optional name for the advice
            priority: Priority of the advice
        """
        super().__init__(name=name or "ModelIntegrityVerification", priority=priority)
        self.verification_function = verification_function
        self.hash_verification = hash_verification
    
    def apply(self, join_point: 'JoinPoint', context: Dict[str, Any]) -> Dict[str, Any]:
        """
        Verify model integrity at the given join point.
        
        Args:
            join_point: The join point where the advice is being applied
            context: The execution context
            
        Returns:
            Dict[str, Any]: The potentially modified context
        """
        # Extract model and metadata
        model = context.get("model") or context.get("local_model") or context.get("global_model")
        if not model:
            logger.warning("No model found in context for integrity verification")
            return context
        
        metadata = context.get("metadata", {})
        if not metadata and hasattr(join_point, "metadata"):
            metadata = join_point.metadata
        
        # Verify model hash if required
        if self.hash_verification and "model_hash" in metadata:
            expected_hash = metadata["model_hash"]
            # In a real implementation, we would compute the hash of the model
            # For now, we'll just simulate it
            actual_hash = self._compute_model_hash(model)
            
            if actual_hash != expected_hash:
                message = f"Model hash mismatch: expected {expected_hash}, got {actual_hash}"
                logger.error(message)
                # Add to security issues in context
                security_issues = context.get("security_issues", [])
                security_issues.append({
                    "type": "integrity_violation",
                    "message": message,
                    "timestamp": time.time(),
                    "severity": "critical"
                })
                context["security_issues"] = security_issues
                # Mark model as compromised
                context["model_compromised"] = True
        
        # Apply custom verification function if provided
        if self.verification_function and model:
            try:
                if not self.verification_function(model):
                    message = "Model failed custom integrity verification"
                    logger.error(message)
                    # Add to security issues in context
                    security_issues = context.get("security_issues", [])
                    security_issues.append({
                        "type": "integrity_violation",
                        "message": message,
                        "timestamp": time.time(),
                        "severity": "critical"
                    })
                    context["security_issues"] = security_issues
                    # Mark model as compromised
                    context["model_compromised"] = True
            except Exception as e:
                logger.error(f"Error in custom model verification: {e}")
        
        # If model is not compromised, add integrity verification timestamp
        if not context.get("model_compromised"):
            context["integrity_verified"] = time.time()
        
        return context
    
    def _compute_model_hash(self, model: Any) -> str:
        """
        Compute a hash of the model for integrity verification.
        
        Args:
            model: The model to hash
            
        Returns:
            str: The computed hash
        """
        # In a real implementation, this would compute a hash of the model parameters
        # For now, we'll just return a placeholder
        return "simulated_model_hash"


class PrivacyPreservingCheck(Advice):
    """
    Advice that checks for privacy-preserving mechanisms in federated learning workflows.
    
    This advice verifies that appropriate privacy-preserving techniques are applied
    to protect sensitive data.
    """
    
    def __init__(
        self,
        required_techniques: List[str] = None,
        privacy_budget: float = None,
        name: str = None,
        priority: int = 80
    ):
        """
        Initialize a new privacy-preserving check advice.
        
        Args:
            required_techniques: List of required privacy-preserving techniques
            privacy_budget: Maximum allowed privacy budget (for differential privacy)
            name: Optional name for the advice
            priority: Priority of the advice
        """
        super().__init__(name=name or "PrivacyPreservingCheck", priority=priority)
        self.required_techniques = required_techniques or ["differential_privacy"]
        self.privacy_budget = privacy_budget
    
    def apply(self, join_point: 'JoinPoint', context: Dict[str, Any]) -> Dict[str, Any]:
        """
        Check privacy-preserving mechanisms at the given join point.
        
        Args:
            join_point: The join point where the advice is being applied
            context: The execution context
            
        Returns:
            Dict[str, Any]: The potentially modified context
        """
        # Extract metadata
        metadata = context.get("metadata", {})
        if not metadata and hasattr(join_point, "metadata"):
            metadata = join_point.metadata
        
        # Check for required privacy-preserving techniques
        applied_techniques = metadata.get("privacy_techniques", [])
        missing_techniques = [tech for tech in self.required_techniques if tech not in applied_techniques]
        
        if missing_techniques:
            message = f"Missing required privacy-preserving techniques: {', '.join(missing_techniques)}"
            logger.warning(message)
            # Add to security issues in context
            security_issues = context.get("security_issues", [])
            security_issues.append({
                "type": "privacy_violation",
                "message": message,
                "timestamp": time.time(),
                "severity": "high"
            })
            context["security_issues"] = security_issues
        
        # Check privacy budget if differential privacy is required
        if "differential_privacy" in self.required_techniques and self.privacy_budget is not None:
            actual_budget = metadata.get("privacy_budget")
            if actual_budget is None:
                message = "No privacy budget specified for differential privacy"
                logger.warning(message)
                # Add to security issues in context
                security_issues = context.get("security_issues", [])
                security_issues.append({
                    "type": "privacy_violation",
                    "message": message,
                    "timestamp": time.time(),
                    "severity": "medium"
                })
                context["security_issues"] = security_issues
            elif actual_budget > self.privacy_budget:
                message = f"Privacy budget exceeded: {actual_budget} > {self.privacy_budget}"
                logger.warning(message)
                # Add to security issues in context
                security_issues = context.get("security_issues", [])
                security_issues.append({
                    "type": "privacy_violation",
                    "message": message,
                    "timestamp": time.time(),
                    "severity": "high"
                })
                context["security_issues"] = security_issues
        
        # If no privacy issues, add privacy verification timestamp
        if not any(issue["type"] == "privacy_violation" for issue in context.get("security_issues", [])):
            context["privacy_verified"] = time.time()
        
        return context


class AuditLogging(Advice):
    """
    Advice that logs audit information for security and compliance purposes.
    
    This advice records detailed information about federated learning operations
    for later audit and analysis.
    """
    
    def __init__(
        self,
        log_level: str = "info",
        include_context: bool = False,
        name: str = None,
        priority: int = 0  # Low priority to run after other security aspects
    ):
        """
        Initialize a new audit logging advice.
        
        Args:
            log_level: Level at which to log audit information
            include_context: Whether to include the full context in audit logs
            name: Optional name for the advice
            priority: Priority of the advice
        """
        super().__init__(name=name or "AuditLogging", priority=priority)
        self.log_level = log_level
        self.include_context = include_context
    
    def apply(self, join_point: 'JoinPoint', context: Dict[str, Any]) -> Dict[str, Any]:
        """
        Log audit information at the given join point.
        
        Args:
            join_point: The join point where the advice is being applied
            context: The execution context
            
        Returns:
            Dict[str, Any]: The potentially modified context
        """
        # Create audit record
        audit_record = {
            "timestamp": time.time(),
            "phase": join_point.phase,
            "event": join_point.event,
            "node_id": join_point.context.get("node_id"),
            "component": join_point.context.get("component"),
            "security_issues": context.get("security_issues", []),
            "compliance_issues": context.get("compliance_issues", [])
        }
        
        # Include full context if requested
        if self.include_context:
            # Filter out large objects that shouldn't be logged
            filtered_context = {k: v for k, v in context.items() if k not in ["model", "data", "local_models"]}
            audit_record["context"] = filtered_context
        
        # Log at appropriate level
        log_message = f"Audit: {join_point.phase}.{join_point.event}"
        if self.log_level == "debug":
            logger.debug(log_message, extra={"audit": audit_record})
        elif self.log_level == "info":
            logger.info(log_message, extra={"audit": audit_record})
        elif self.log_level == "warning":
            logger.warning(log_message, extra={"audit": audit_record})
        elif self.log_level == "error":
            logger.error(log_message, extra={"audit": audit_record})
        
        # Add audit record to context
        audit_logs = context.get("audit_logs", [])
        audit_logs.append(audit_record)
        context["audit_logs"] = audit_logs
        
        return context


class SecurityError(Exception):
    """Exception raised for security policy violations."""
    pass


# Pre-defined aspects for common security scenarios

def create_security_policy_enforcement_aspect(
    policies: Dict[str, Any],
    enforcement_level: str = "warning",
    phase_pattern: str = "*",
    event_pattern: str = "before_*"  # Enforce security before operations
) -> Aspect:
    """
    Create an aspect for enforcing security policies.
    
    Args:
        policies: Dictionary of security policies to enforce
        enforcement_level: Level of enforcement ("warning", "error", or "block")
        phase_pattern: Pattern to match the phase
        event_pattern: Pattern to match the event
        
    Returns:
        Aspect: The created aspect
    """
    advice = SecurityPolicyEnforcement(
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
        name="SecurityPolicyEnforcementAspect"
    )


def create_model_integrity_verification_aspect(
    verification_function: Callable[[Any], bool] = None,
    hash_verification: bool = True,
    phase_pattern: str = "aggregation",
    event_pattern: str = "before_aggregation"  # Verify integrity before aggregation
) -> Aspect:
    """
    Create an aspect for verifying model integrity.
    
    Args:
        verification_function: Custom function to verify model integrity
        hash_verification: Whether to verify model hash
        phase_pattern: Pattern to match the phase
        event_pattern: Pattern to match the event
        
    Returns:
        Aspect: The created aspect
    """
    advice = ModelIntegrityVerification(
        verification_function=verification_function,
        hash_verification=hash_verification
    )
    
    pointcut = Pointcut(
        phase_pattern=phase_pattern,
        event_pattern=event_pattern
    )
    
    return Aspect(
        pointcut=pointcut,
        advice=advice,
        name="ModelIntegrityVerificationAspect"
    )


def create_privacy_preserving_check_aspect(
    required_techniques: List[str] = None,
    privacy_budget: float = None,
    phase_pattern: str = "training",
    event_pattern: str = "before_training"  # Check privacy before training
) -> Aspect:
    """
    Create an aspect for checking privacy-preserving mechanisms.
    
    Args:
        required_techniques: List of required privacy-preserving techniques
        privacy_budget: Maximum allowed privacy budget (for differential privacy)
        phase_pattern: Pattern to match the phase
        event_pattern: Pattern to match the event
        
    Returns:
        Aspect: The created aspect
    """
    advice = PrivacyPreservingCheck(
        required_techniques=required_techniques,
        privacy_budget=privacy_budget
    )
    
    pointcut = Pointcut(
        phase_pattern=phase_pattern,
        event_pattern=event_pattern
    )
    
    return Aspect(
        pointcut=pointcut,
        advice=advice,
        name="PrivacyPreservingCheckAspect"
    )


def create_audit_logging_aspect(
    log_level: str = "info",
    include_context: bool = False,
    phase_pattern: str = "*",
    event_pattern: str = "*"  # Log all events
) -> Aspect:
    """
    Create an aspect for audit logging.
    
    Args:
        log_level: Level at which to log audit information
        include_context: Whether to include the full context in audit logs
        phase_pattern: Pattern to match the phase
        event_pattern: Pattern to match the event
        
    Returns:
        Aspect: The created aspect
    """
    advice = AuditLogging(
        log_level=log_level,
        include_context=include_context
    )
    
    pointcut = Pointcut(
        phase_pattern=phase_pattern,
        event_pattern=event_pattern
    )
    
    return Aspect(
        pointcut=pointcut,
        advice=advice,
        name="AuditLoggingAspect"
    )
