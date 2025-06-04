"""
AspectFL - FAIR Compliance Aspects

This module implements aspects for monitoring and enforcing FAIR compliance
in federated learning workflows.
"""

import logging
import time
from typing import Dict, Any, List, Optional

from aspectfl.core.base import Advice, Pointcut, Aspect

# Configure logging
logger = logging.getLogger(__name__)


class MetadataCompleteness(Advice):
    """
    Advice that checks and enforces metadata completeness according to FAIR principles.
    
    This advice verifies that required metadata fields are present and complete,
    generating warnings or errors for missing or incomplete metadata.
    """
    
    def __init__(
        self,
        required_fields: List[str],
        recommended_fields: List[str] = None,
        strict: bool = False,
        name: str = None,
        priority: int = 10
    ):
        """
        Initialize a new metadata completeness advice.
        
        Args:
            required_fields: List of metadata fields that must be present
            recommended_fields: List of metadata fields that should be present
            strict: If True, missing required fields will cause an exception
            name: Optional name for the advice
            priority: Priority of the advice
        """
        super().__init__(name=name or "MetadataCompleteness", priority=priority)
        self.required_fields = required_fields
        self.recommended_fields = recommended_fields or []
        self.strict = strict
    
    def apply(self, join_point: 'JoinPoint', context: Dict[str, Any]) -> Dict[str, Any]:
        """
        Check metadata completeness at the given join point.
        
        Args:
            join_point: The join point where the advice is being applied
            context: The execution context
            
        Returns:
            Dict[str, Any]: The potentially modified context
        """
        # Extract metadata from context or join point
        metadata = context.get("metadata", {})
        if not metadata and hasattr(join_point, "metadata"):
            metadata = join_point.metadata
        
        # Check required fields
        missing_required = [field for field in self.required_fields if field not in metadata]
        if missing_required:
            message = f"Missing required metadata fields: {', '.join(missing_required)}"
            if self.strict:
                raise ValueError(message)
            else:
                logger.warning(message)
                # Add to compliance issues in context
                compliance_issues = context.get("compliance_issues", [])
                compliance_issues.append({
                    "type": "metadata_completeness",
                    "severity": "high",
                    "message": message,
                    "timestamp": time.time()
                })
                context["compliance_issues"] = compliance_issues
        
        # Check recommended fields
        missing_recommended = [field for field in self.recommended_fields if field not in metadata]
        if missing_recommended:
            message = f"Missing recommended metadata fields: {', '.join(missing_recommended)}"
            logger.info(message)
            # Add to compliance issues in context
            compliance_issues = context.get("compliance_issues", [])
            compliance_issues.append({
                "type": "metadata_completeness",
                "severity": "medium",
                "message": message,
                "timestamp": time.time()
            })
            context["compliance_issues"] = compliance_issues
        
        # Calculate completeness score
        total_fields = len(self.required_fields) + len(self.recommended_fields)
        if total_fields > 0:
            present_fields = (
                len(self.required_fields) - len(missing_required) +
                len(self.recommended_fields) - len(missing_recommended)
            )
            completeness_score = present_fields / total_fields
            
            # Add score to context
            fair_metrics = context.get("fair_metrics", {})
            fair_metrics["metadata_completeness"] = completeness_score
            context["fair_metrics"] = fair_metrics
        
        return context


class AccessibilityVerification(Advice):
    """
    Advice that verifies data and model accessibility according to FAIR principles.
    
    This advice checks that data and models can be accessed through standardized
    protocols and that appropriate authentication and authorization are in place.
    """
    
    def __init__(
        self,
        access_protocols: List[str],
        auth_required: bool = True,
        name: str = None,
        priority: int = 20
    ):
        """
        Initialize a new accessibility verification advice.
        
        Args:
            access_protocols: List of supported access protocols
            auth_required: Whether authentication is required for access
            name: Optional name for the advice
            priority: Priority of the advice
        """
        super().__init__(name=name or "AccessibilityVerification", priority=priority)
        self.access_protocols = access_protocols
        self.auth_required = auth_required
    
    def apply(self, join_point: 'JoinPoint', context: Dict[str, Any]) -> Dict[str, Any]:
        """
        Verify accessibility at the given join point.
        
        Args:
            join_point: The join point where the advice is being applied
            context: The execution context
            
        Returns:
            Dict[str, Any]: The potentially modified context
        """
        # Extract metadata from context or join point
        metadata = context.get("metadata", {})
        if not metadata and hasattr(join_point, "metadata"):
            metadata = join_point.metadata
        
        # Check access protocol
        protocol = metadata.get("access_protocol")
        if not protocol:
            message = "No access protocol specified in metadata"
            logger.warning(message)
            # Add to compliance issues in context
            compliance_issues = context.get("compliance_issues", [])
            compliance_issues.append({
                "type": "accessibility",
                "severity": "high",
                "message": message,
                "timestamp": time.time()
            })
            context["compliance_issues"] = compliance_issues
        elif protocol not in self.access_protocols:
            message = f"Unsupported access protocol: {protocol}. Supported protocols: {', '.join(self.access_protocols)}"
            logger.warning(message)
            # Add to compliance issues in context
            compliance_issues = context.get("compliance_issues", [])
            compliance_issues.append({
                "type": "accessibility",
                "severity": "high",
                "message": message,
                "timestamp": time.time()
            })
            context["compliance_issues"] = compliance_issues
        
        # Check authentication
        if self.auth_required and not metadata.get("authentication"):
            message = "Authentication required but not specified in metadata"
            logger.warning(message)
            # Add to compliance issues in context
            compliance_issues = context.get("compliance_issues", [])
            compliance_issues.append({
                "type": "accessibility",
                "severity": "high",
                "message": message,
                "timestamp": time.time()
            })
            context["compliance_issues"] = compliance_issues
        
        # Calculate accessibility score
        accessibility_score = 1.0
        if not protocol:
            accessibility_score -= 0.5
        elif protocol not in self.access_protocols:
            accessibility_score -= 0.3
        
        if self.auth_required and not metadata.get("authentication"):
            accessibility_score -= 0.3
        
        # Add score to context
        fair_metrics = context.get("fair_metrics", {})
        fair_metrics["accessibility"] = max(0.0, accessibility_score)
        context["fair_metrics"] = fair_metrics
        
        return context


class InteroperabilityAssessment(Advice):
    """
    Advice that assesses data and model interoperability according to FAIR principles.
    
    This advice checks that data and models use standardized formats and vocabularies
    to ensure interoperability across different systems and platforms.
    """
    
    def __init__(
        self,
        standard_formats: List[str],
        standard_vocabularies: List[str] = None,
        name: str = None,
        priority: int = 15
    ):
        """
        Initialize a new interoperability assessment advice.
        
        Args:
            standard_formats: List of supported standard formats
            standard_vocabularies: List of supported standard vocabularies
            name: Optional name for the advice
            priority: Priority of the advice
        """
        super().__init__(name=name or "InteroperabilityAssessment", priority=priority)
        self.standard_formats = standard_formats
        self.standard_vocabularies = standard_vocabularies or []
    
    def apply(self, join_point: 'JoinPoint', context: Dict[str, Any]) -> Dict[str, Any]:
        """
        Assess interoperability at the given join point.
        
        Args:
            join_point: The join point where the advice is being applied
            context: The execution context
            
        Returns:
            Dict[str, Any]: The potentially modified context
        """
        # Extract metadata from context or join point
        metadata = context.get("metadata", {})
        if not metadata and hasattr(join_point, "metadata"):
            metadata = join_point.metadata
        
        # Check data format
        data_format = metadata.get("data_format")
        if not data_format:
            message = "No data format specified in metadata"
            logger.warning(message)
            # Add to compliance issues in context
            compliance_issues = context.get("compliance_issues", [])
            compliance_issues.append({
                "type": "interoperability",
                "severity": "medium",
                "message": message,
                "timestamp": time.time()
            })
            context["compliance_issues"] = compliance_issues
        elif data_format not in self.standard_formats:
            message = f"Non-standard data format: {data_format}. Recommended formats: {', '.join(self.standard_formats)}"
            logger.warning(message)
            # Add to compliance issues in context
            compliance_issues = context.get("compliance_issues", [])
            compliance_issues.append({
                "type": "interoperability",
                "severity": "medium",
                "message": message,
                "timestamp": time.time()
            })
            context["compliance_issues"] = compliance_issues
        
        # Check vocabulary
        if self.standard_vocabularies:
            vocabulary = metadata.get("vocabulary")
            if not vocabulary:
                message = "No vocabulary specified in metadata"
                logger.info(message)
                # Add to compliance issues in context
                compliance_issues = context.get("compliance_issues", [])
                compliance_issues.append({
                    "type": "interoperability",
                    "severity": "low",
                    "message": message,
                    "timestamp": time.time()
                })
                context["compliance_issues"] = compliance_issues
            elif vocabulary not in self.standard_vocabularies:
                message = f"Non-standard vocabulary: {vocabulary}. Recommended vocabularies: {', '.join(self.standard_vocabularies)}"
                logger.info(message)
                # Add to compliance issues in context
                compliance_issues = context.get("compliance_issues", [])
                compliance_issues.append({
                    "type": "interoperability",
                    "severity": "low",
                    "message": message,
                    "timestamp": time.time()
                })
                context["compliance_issues"] = compliance_issues
        
        # Calculate interoperability score
        interoperability_score = 1.0
        if not data_format:
            interoperability_score -= 0.4
        elif data_format not in self.standard_formats:
            interoperability_score -= 0.2
        
        if self.standard_vocabularies:
            vocabulary = metadata.get("vocabulary")
            if not vocabulary:
                interoperability_score -= 0.3
            elif vocabulary not in self.standard_vocabularies:
                interoperability_score -= 0.1
        
        # Add score to context
        fair_metrics = context.get("fair_metrics", {})
        fair_metrics["interoperability"] = max(0.0, interoperability_score)
        context["fair_metrics"] = fair_metrics
        
        return context


class ReusabilityTracking(Advice):
    """
    Advice that tracks and enhances data and model reusability according to FAIR principles.
    
    This advice checks for proper licensing, provenance information, and usage documentation
    to ensure that data and models can be effectively reused.
    """
    
    def __init__(
        self,
        required_reuse_fields: List[str] = None,
        name: str = None,
        priority: int = 5
    ):
        """
        Initialize a new reusability tracking advice.
        
        Args:
            required_reuse_fields: List of metadata fields required for reusability
            name: Optional name for the advice
            priority: Priority of the advice
        """
        super().__init__(name=name or "ReusabilityTracking", priority=priority)
        self.required_reuse_fields = required_reuse_fields or ["license", "provenance", "usage_notes"]
    
    def apply(self, join_point: 'JoinPoint', context: Dict[str, Any]) -> Dict[str, Any]:
        """
        Track and enhance reusability at the given join point.
        
        Args:
            join_point: The join point where the advice is being applied
            context: The execution context
            
        Returns:
            Dict[str, Any]: The potentially modified context
        """
        # Extract metadata from context or join point
        metadata = context.get("metadata", {})
        if not metadata and hasattr(join_point, "metadata"):
            metadata = join_point.metadata
        
        # Check required reusability fields
        missing_fields = [field for field in self.required_reuse_fields if field not in metadata]
        if missing_fields:
            message = f"Missing reusability metadata fields: {', '.join(missing_fields)}"
            logger.warning(message)
            # Add to compliance issues in context
            compliance_issues = context.get("compliance_issues", [])
            compliance_issues.append({
                "type": "reusability",
                "severity": "medium",
                "message": message,
                "timestamp": time.time()
            })
            context["compliance_issues"] = compliance_issues
        
        # Check license specifically
        if "license" in self.required_reuse_fields and "license" not in metadata:
            message = "No license specified in metadata"
            logger.warning(message)
            # Add to compliance issues in context
            compliance_issues = context.get("compliance_issues", [])
            compliance_issues.append({
                "type": "reusability",
                "severity": "high",
                "message": message,
                "timestamp": time.time()
            })
            context["compliance_issues"] = compliance_issues
        
        # Calculate reusability score
        if self.required_reuse_fields:
            present_fields = len(self.required_reuse_fields) - len(missing_fields)
            reusability_score = present_fields / len(self.required_reuse_fields)
            
            # License is especially important for reusability
            if "license" in self.required_reuse_fields and "license" not in metadata:
                reusability_score *= 0.7  # Penalize missing license more heavily
            
            # Add score to context
            fair_metrics = context.get("fair_metrics", {})
            fair_metrics["reusability"] = reusability_score
            context["fair_metrics"] = fair_metrics
        
        return context


class FAIRComplianceMonitoring(Advice):
    """
    Comprehensive advice that monitors overall FAIR compliance.
    
    This advice aggregates metrics from individual FAIR aspects and
    provides an overall compliance score and recommendations.
    """
    
    def __init__(
        self,
        weights: Dict[str, float] = None,
        threshold: float = 0.7,
        name: str = None,
        priority: int = 0  # Low priority to run after other FAIR aspects
    ):
        """
        Initialize a new FAIR compliance monitoring advice.
        
        Args:
            weights: Weights for each FAIR component (F, A, I, R)
            threshold: Threshold for acceptable FAIR compliance
            name: Optional name for the advice
            priority: Priority of the advice
        """
        super().__init__(name=name or "FAIRComplianceMonitoring", priority=priority)
        self.weights = weights or {
            "findability": 0.25,
            "accessibility": 0.25,
            "interoperability": 0.25,
            "reusability": 0.25
        }
        self.threshold = threshold
    
    def apply(self, join_point: 'JoinPoint', context: Dict[str, Any]) -> Dict[str, Any]:
        """
        Monitor overall FAIR compliance at the given join point.
        
        Args:
            join_point: The join point where the advice is being applied
            context: The execution context
            
        Returns:
            Dict[str, Any]: The potentially modified context
        """
        # Extract FAIR metrics from context
        fair_metrics = context.get("fair_metrics", {})
        
        # Map specific metrics to FAIR components
        component_metrics = {
            "findability": fair_metrics.get("metadata_completeness", 0.0),
            "accessibility": fair_metrics.get("accessibility", 0.0),
            "interoperability": fair_metrics.get("interoperability", 0.0),
            "reusability": fair_metrics.get("reusability", 0.0)
        }
        
        # Calculate weighted FAIR score
        fair_score = 0.0
        for component, weight in self.weights.items():
            fair_score += weight * component_metrics.get(component, 0.0)
        
        # Add overall score to context
        fair_metrics["overall"] = fair_score
        context["fair_metrics"] = fair_metrics
        
        # Generate recommendations based on scores
        recommendations = []
        
        if component_metrics.get("findability", 0.0) < self.threshold:
            recommendations.append("Improve metadata completeness to enhance findability")
        
        if component_metrics.get("accessibility", 0.0) < self.threshold:
            recommendations.append("Ensure proper access protocols and authentication mechanisms")
        
        if component_metrics.get("interoperability", 0.0) < self.threshold:
            recommendations.append("Use standard data formats and vocabularies to improve interoperability")
        
        if component_metrics.get("reusability", 0.0) < self.threshold:
            recommendations.append("Add license, provenance, and usage documentation to enhance reusability")
        
        # Add recommendations to context
        if recommendations:
            context["fair_recommendations"] = recommendations
        
        # Log overall compliance status
        if fair_score >= self.threshold:
            logger.info(f"FAIR compliance acceptable: {fair_score:.2f} >= {self.threshold:.2f}")
        else:
            logger.warning(f"FAIR compliance below threshold: {fair_score:.2f} < {self.threshold:.2f}")
            # Add to compliance issues in context
            compliance_issues = context.get("compliance_issues", [])
            compliance_issues.append({
                "type": "fair_compliance",
                "severity": "high",
                "message": f"Overall FAIR compliance score ({fair_score:.2f}) below threshold ({self.threshold:.2f})",
                "timestamp": time.time()
            })
            context["compliance_issues"] = compliance_issues
        
        return context


# Pre-defined aspects for common FAIR compliance scenarios

def create_metadata_completeness_aspect(
    required_fields: List[str],
    recommended_fields: List[str] = None,
    strict: bool = False,
    phase_pattern: str = "*",
    event_pattern: str = "*"
) -> Aspect:
    """
    Create an aspect for monitoring metadata completeness.
    
    Args:
        required_fields: List of metadata fields that must be present
        recommended_fields: List of metadata fields that should be present
        strict: If True, missing required fields will cause an exception
        phase_pattern: Pattern to match the phase
        event_pattern: Pattern to match the event
        
    Returns:
        Aspect: The created aspect
    """
    advice = MetadataCompleteness(
        required_fields=required_fields,
        recommended_fields=recommended_fields,
        strict=strict
    )
    
    pointcut = Pointcut(
        phase_pattern=phase_pattern,
        event_pattern=event_pattern
    )
    
    return Aspect(
        pointcut=pointcut,
        advice=advice,
        name="MetadataCompletenessAspect"
    )


def create_accessibility_verification_aspect(
    access_protocols: List[str],
    auth_required: bool = True,
    phase_pattern: str = "*",
    event_pattern: str = "*"
) -> Aspect:
    """
    Create an aspect for verifying accessibility.
    
    Args:
        access_protocols: List of supported access protocols
        auth_required: Whether authentication is required for access
        phase_pattern: Pattern to match the phase
        event_pattern: Pattern to match the event
        
    Returns:
        Aspect: The created aspect
    """
    advice = AccessibilityVerification(
        access_protocols=access_protocols,
        auth_required=auth_required
    )
    
    pointcut = Pointcut(
        phase_pattern=phase_pattern,
        event_pattern=event_pattern
    )
    
    return Aspect(
        pointcut=pointcut,
        advice=advice,
        name="AccessibilityVerificationAspect"
    )


def create_interoperability_assessment_aspect(
    standard_formats: List[str],
    standard_vocabularies: List[str] = None,
    phase_pattern: str = "*",
    event_pattern: str = "*"
) -> Aspect:
    """
    Create an aspect for assessing interoperability.
    
    Args:
        standard_formats: List of supported standard formats
        standard_vocabularies: List of supported standard vocabularies
        phase_pattern: Pattern to match the phase
        event_pattern: Pattern to match the event
        
    Returns:
        Aspect: The created aspect
    """
    advice = InteroperabilityAssessment(
        standard_formats=standard_formats,
        standard_vocabularies=standard_vocabularies
    )
    
    pointcut = Pointcut(
        phase_pattern=phase_pattern,
        event_pattern=event_pattern
    )
    
    return Aspect(
        pointcut=pointcut,
        advice=advice,
        name="InteroperabilityAssessmentAspect"
    )


def create_reusability_tracking_aspect(
    required_reuse_fields: List[str] = None,
    phase_pattern: str = "*",
    event_pattern: str = "*"
) -> Aspect:
    """
    Create an aspect for tracking reusability.
    
    Args:
        required_reuse_fields: List of metadata fields required for reusability
        phase_pattern: Pattern to match the phase
        event_pattern: Pattern to match the event
        
    Returns:
        Aspect: The created aspect
    """
    advice = ReusabilityTracking(
        required_reuse_fields=required_reuse_fields
    )
    
    pointcut = Pointcut(
        phase_pattern=phase_pattern,
        event_pattern=event_pattern
    )
    
    return Aspect(
        pointcut=pointcut,
        advice=advice,
        name="ReusabilityTrackingAspect"
    )


def create_fair_compliance_monitoring_aspect(
    weights: Dict[str, float] = None,
    threshold: float = 0.7,
    phase_pattern: str = "*",
    event_pattern: str = "after_*"  # Run after other events to aggregate metrics
) -> Aspect:
    """
    Create an aspect for monitoring overall FAIR compliance.
    
    Args:
        weights: Weights for each FAIR component (F, A, I, R)
        threshold: Threshold for acceptable FAIR compliance
        phase_pattern: Pattern to match the phase
        event_pattern: Pattern to match the event
        
    Returns:
        Aspect: The created aspect
    """
    advice = FAIRComplianceMonitoring(
        weights=weights,
        threshold=threshold
    )
    
    pointcut = Pointcut(
        phase_pattern=phase_pattern,
        event_pattern=event_pattern
    )
    
    return Aspect(
        pointcut=pointcut,
        advice=advice,
        name="FAIRComplianceMonitoringAspect"
    )
