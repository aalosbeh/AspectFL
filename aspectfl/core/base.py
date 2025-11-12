"""
AspectFL Core Module

This module contains the core components of the AspectFL framework, including
the base classes for federated learning, aspect weaving, and the semantic join point model.
"""

import abc
import logging
import uuid
import fnmatch
from typing import Dict, List, Any, Tuple, Optional, Union, Callable

import numpy as np

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)


class JoinPoint:
    """
    Represents a semantic join point in the federated learning workflow.
    
    A join point is a specific point in the execution of a federated learning
    workflow where aspects can be woven in.
    
    Attributes:
        phase (str): The phase of the federated learning process (e.g., 'training', 'aggregation')
        event (str): The specific event within the phase (e.g., 'before_update', 'after_aggregation')
        context (Dict[str, Any]): Contextual information about the join point
        metadata (Dict[str, Any]): Additional metadata associated with the join point
        id (str): Unique identifier for the join point
    """
    phase: str
    event: str
    context: Dict[str, Any]
    metadata: Dict[str, Any]
    id: str
    
    def __init__(
        self, 
        phase: str, 
        event: str, 
        context: Optional[Dict[str, Any]] = None,
        metadata: Optional[Dict[str, Any]] = None
    ):
        """
        Initialize a new join point.
        
        Args:
            phase: The phase of the federated learning process
            event: The specific event within the phase
            context: Contextual information about the join point
            metadata: Additional metadata associated with the join point
        """
        self.phase = phase
        self.event = event
        self.context = context or {}
        self.metadata = metadata or {}
        self.id = str(uuid.uuid4())
    
    def __str__(self) -> str:
        """String representation of the join point."""
        return f"JoinPoint(phase={self.phase}, event={self.event}, id={self.id})"
    
    def matches(self, pointcut: 'Pointcut') -> bool:
        """
        Check if this join point matches the given pointcut.
        
        Args:
            pointcut: The pointcut to match against
            
        Returns:
            bool: True if the join point matches the pointcut, False otherwise
        """
        return pointcut.matches(self)


class Pointcut:
    """
    Defines a set of join points where an aspect should be applied.
    
    Attributes:
        phase_pattern (str): Pattern to match the phase
        event_pattern (str): Pattern to match the event
        context_conditions (Dict[str, Any]): Conditions on the context
        metadata_conditions (Dict[str, Any]): Conditions on the metadata
    """
    phase_pattern: str
    event_pattern: str
    context_conditions: Dict[str, Any]
    metadata_conditions: Dict[str, Any]
    
    def __init__(
        self, 
        phase_pattern: str = "*", 
        event_pattern: str = "*", 
        context_conditions: Optional[Dict[str, Any]] = None,
        metadata_conditions: Optional[Dict[str, Any]] = None
    ):
        """
        Initialize a new pointcut.
        
        Args:
            phase_pattern: Pattern to match the phase (supports wildcards)
            event_pattern: Pattern to match the event (supports wildcards)
            context_conditions: Conditions that must be satisfied by the context
            metadata_conditions: Conditions that must be satisfied by the metadata
        """
        self.phase_pattern = phase_pattern
        self.event_pattern = event_pattern
        self.context_conditions = context_conditions or {}
        self.metadata_conditions = metadata_conditions or {}
    
    def matches(self, join_point: JoinPoint) -> bool:
        """
        Check if the given join point matches this pointcut using fnmatch for robust pattern matching.
        
        Args:
            join_point: The join point to check
            
        Returns:
            bool: True if the join point matches the pointcut, False otherwise
        """
        try:
            # Check phase and event patterns with fnmatch
            if not fnmatch.fnmatch(join_point.phase, self.phase_pattern):
                return False

            if not fnmatch.fnmatch(join_point.event, self.event_pattern):
                return False

            # Check context conditions
            for key, value in self.context_conditions.items():
                if key not in join_point.context or join_point.context[key] != value:
                    return False

            # Check metadata conditions
            for key, value in self.metadata_conditions.items():
                if key not in join_point.metadata or join_point.metadata[key] != value:
                    return False

            return True
        except Exception as e:
            logger.error(f"Error matching pointcut: {e}")
            return False


class Advice(abc.ABC):
    """
    Abstract base class for advice that can be applied at join points.
    
    Advice represents the action to be taken when an aspect is woven at a join point.
    """
    name: str
    priority: int
    
    def __init__(self, name: Optional[str] = None, priority: int = 0):
        """
        Initialize a new advice.
        
        Args:
            name: Optional name for the advice
            priority: Priority of the advice (higher values mean higher priority)
        """
        self.name = name or self.__class__.__name__
        self.priority = priority
    
    @abc.abstractmethod
    def apply(self, join_point: JoinPoint, context: Dict[str, Any]) -> Dict[str, Any]:
        """
        Apply the advice at the given join point.
        
        Args:
            join_point: The join point where the advice is being applied
            context: The execution context
            
        Returns:
            Dict[str, Any]: The potentially modified context
        """
        raise NotImplementedError


class Aspect:
    """
    Represents an aspect in the AspectFL framework.
    
    An aspect combines a pointcut (where to apply) with advice (what to do).
    
    Attributes:
        pointcut (Pointcut): The pointcut defining where the aspect applies
        advice (Advice): The advice defining what the aspect does
        name (str): Name of the aspect
        enabled (bool): Whether the aspect is enabled
    """
    pointcut: Pointcut
    advice: Advice
    name: str
    enabled: bool
    
    def __init__(self, pointcut: Pointcut, advice: Advice, name: Optional[str] = None, enabled: bool = True):
        """
        Initialize a new aspect.
        
        Args:
            pointcut: The pointcut defining where the aspect applies
            advice: The advice defining what the aspect does
            name: Optional name for the aspect
            enabled: Whether the aspect is enabled
        """
        self.pointcut = pointcut
        self.advice = advice
        self.name = name or f"{advice.name}Aspect"
        self.enabled = enabled
    
    def applies_to(self, join_point: JoinPoint) -> bool:
        """
        Check if this aspect applies to the given join point.
        
        Args:
            join_point: The join point to check
            
        Returns:
            bool: True if the aspect applies to the join point, False otherwise
        """
        return self.enabled and self.pointcut.matches(join_point)
    
    def apply(self, join_point: JoinPoint, context: Dict[str, Any]) -> Dict[str, Any]:
        """
        Apply the aspect's advice at the given join point.
        
        Args:
            join_point: The join point where the aspect is being applied
            context: The execution context
            
        Returns:
            Dict[str, Any]: The potentially modified context
        """
        try:
            logger.debug(f"Applying aspect {self.name} at {join_point}")
            return self.advice.apply(join_point, context)
        except Exception as e:
            logger.error(f"Error applying aspect {self.name} at {join_point}: {e}")
            # Depending on the desired behavior, you might want to re-raise the exception
            # or return the context unchanged. For now, we return the context unchanged.
            return context


class AspectWeaver:
    """
    Responsible for weaving aspects into the federated learning workflow.
    
    The aspect weaver maintains a registry of aspects and applies them at appropriate join points.
    
    Attributes:
        aspects (List[Aspect]): The registered aspects
    """
    aspects: List[Aspect]
    
    def __init__(self):
        """Initialize a new aspect weaver with an empty aspect registry."""
        self.aspects = []
    
    def register_aspect(self, aspect: Aspect) -> None:
        """
        Register an aspect with the weaver.
        
        Args:
            aspect: The aspect to register
        """
        self.aspects.append(aspect)
        logger.info(f"Registered aspect: {aspect.name}")
    
    def unregister_aspect(self, aspect: Aspect) -> None:
        """
        Unregister an aspect from the weaver.
        
        Args:
            aspect: The aspect to unregister
        """
        if aspect in self.aspects:
            self.aspects.remove(aspect)
            logger.info(f"Unregistered aspect: {aspect.name}")
    
    def get_applicable_aspects(self, join_point: JoinPoint) -> List[Aspect]:
        """
        Get all aspects that apply to the given join point.
        
        Args:
            join_point: The join point to check
            
        Returns:
            List[Aspect]: The applicable aspects, sorted by priority
        """
        applicable = [aspect for aspect in self.aspects if aspect.applies_to(join_point)]
        # Sort by priority (higher values first)
        return sorted(applicable, key=lambda a: a.advice.priority, reverse=True)
    
    def weave(self, join_point: JoinPoint, context: Dict[str, Any]) -> Dict[str, Any]:
        """
        Weave all applicable aspects at the given join point.
        
        Args:
            join_point: The join point where aspects should be woven
            context: The execution context
            
        Returns:
            Dict[str, Any]: The potentially modified context after all aspects have been applied
        """
        applicable_aspects = self.get_applicable_aspects(join_point)
        
        if not applicable_aspects:
            logger.debug(f"No applicable aspects for {join_point}")
            return context
        
        logger.debug(f"Weaving {len(applicable_aspects)} aspects at {join_point}")
        
        # Apply each aspect in order of priority
        current_context = context.copy()
        for aspect in applicable_aspects:
            try:
                current_context = aspect.apply(join_point, current_context)
            except Exception as e:
                logger.error(f"Error applying aspect {aspect.name}: {e}")
        
        return current_context


class FederatedNode:
    """
    Represents a node in the federated learning network.
    
    Attributes:
        node_id (str): Unique identifier for the node
        weaver (AspectWeaver): The aspect weaver for this node
        data (Any): The local data for this node
        model (Any): The local model for this node
        metadata (Dict[str, Any]): Additional metadata for this node
    """
    node_id: str
    weaver: AspectWeaver
    data: Any
    model: Any
    metadata: Dict[str, Any]
    
    def __init__(
        self, 
        node_id: Optional[str] = None,
        weaver: Optional[AspectWeaver] = None,
        data: Any = None, 
        model: Any = None, 
        metadata: Optional[Dict[str, Any]] = None
    ):
        """
        Initialize a new federated node.
        
        Args:
            node_id: Unique identifier for the node
            weaver: The aspect weaver for this node
            data: The local data for this node
            model: The local model for this node
            metadata: Additional metadata for this node
        """
        self.node_id = node_id or str(uuid.uuid4())
        self.weaver = weaver or AspectWeaver()
        self.data = data
        self.model = model
        self.metadata = metadata or {}
    
    def create_join_point(
        self, 
        phase: str, 
        event: str, 
        context: Dict[str, Any] = None, 
        metadata: Dict[str, Any] = None
    ) -> JoinPoint:
        """
        Create a join point for this node.
        
        Args:
            phase: The phase of the federated learning process
            event: The specific event within the phase
            context: Contextual information about the join point
            metadata: Additional metadata associated with the join point
            
        Returns:
            JoinPoint: The created join point
        """
        # Merge node metadata with join point metadata
        merged_metadata = {**self.metadata, **(metadata or {})}
        
        # Add node_id to context
        merged_context = {**(context or {}), "node_id": self.node_id}
        
        return JoinPoint(phase, event, merged_context, merged_metadata)
    
    def execute_with_aspects(
        self, 
        phase: str, 
        event: str, 
        context: Dict[str, Any], 
        metadata: Dict[str, Any] = None
    ) -> Dict[str, Any]:
        """
        Execute a phase with aspect weaving.
        
        Args:
            phase: The phase of the federated learning process
            event: The specific event within the phase
            context: The execution context
            metadata: Additional metadata for the join point
            
        Returns:
            Dict[str, Any]: The potentially modified context after aspect weaving
        """
        join_point = self.create_join_point(phase, event, context, metadata)
        return self.weaver.weave(join_point, context)
    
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
            "config": config
        }
        
        # Before training join point
        context = self.execute_with_aspects(
            phase="training",
            event="before_training",
            context=context
        )
        
        # Actual training would happen here
        # For now, we just simulate it
        logger.info(f"Node {self.node_id}: Training local model")
        
        # After training join point
        context = self.execute_with_aspects(
            phase="training",
            event="after_training",
            context=context
        )
        
        # Update local model
        self.model = context.get("local_model", self.model)
        
        return self.model


class FederatedAggregator:
    """
    Responsible for aggregating models from multiple federated nodes.
    
    Attributes:
        weaver (AspectWeaver): The aspect weaver for the aggregator
        metadata (Dict[str, Any]): Additional metadata for the aggregator
    """
    weaver: AspectWeaver
    metadata: Dict[str, Any]
    
    def __init__(self, weaver: Optional[AspectWeaver] = None, metadata: Optional[Dict[str, Any]] = None):
        """
        Initialize a new federated aggregator.
        
        Args:
            weaver: The aspect weaver for the aggregator
            metadata: Additional metadata for the aggregator
        """
        self.weaver = weaver or AspectWeaver()
        self.metadata = metadata or {}
    
    def create_join_point(
        self, 
        phase: str, 
        event: str, 
        context: Dict[str, Any] = None, 
        metadata: Dict[str, Any] = None
    ) -> JoinPoint:
        """
        Create a join point for the aggregator.
        
        Args:
            phase: The phase of the federated learning process
            event: The specific event within the phase
            context: Contextual information about the join point
            metadata: Additional metadata associated with the join point
            
        Returns:
            JoinPoint: The created join point
        """
        # Merge aggregator metadata with join point metadata
        merged_metadata = {**self.metadata, **(metadata or {})}
        
        # Add aggregator identifier to context
        merged_context = {**(context or {}), "component": "aggregator"}
        
        return JoinPoint(phase, event, merged_context, merged_metadata)
    
    def execute_with_aspects(
        self, 
        phase: str, 
        event: str, 
        context: Dict[str, Any], 
        metadata: Dict[str, Any] = None
    ) -> Dict[str, Any]:
        """
        Execute a phase with aspect weaving.
        
        Args:
            phase: The phase of the federated learning process
            event: The specific event within the phase
            context: The execution context
            metadata: Additional metadata for the join point
            
        Returns:
            Dict[str, Any]: The potentially modified context after aspect weaving
        """
        join_point = self.create_join_point(phase, event, context, metadata)
        return self.weaver.weave(join_point, context)
    
    def aggregate(
        self, 
        local_models: List[Any], 
        weights: List[float] = None, 
        metadata_list: List[Dict[str, Any]] = None
    ) -> Tuple[Any, Dict[str, Any]]:
        """
        Aggregate local models into a global model.
        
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
            "metadata_list": metadata_list
        }
        
        # Before aggregation join point
        context = self.execute_with_aspects(
            phase="aggregation",
            event="before_aggregation",
            context=context
        )
        
        # Actual aggregation would happen here
        # For now, we just simulate it
        logger.info("Aggregating models")
        
        # After aggregation join point
        context = self.execute_with_aspects(
            phase="aggregation",
            event="after_aggregation",
            context=context
        )
        
        # Extract global model and provenance
        global_model = context.get("global_model")
        provenance = context.get("provenance", {})
        
        return global_model, provenance


class FederatedLearningCoordinator:
    """
    Coordinates the federated learning process across multiple nodes.
    
    Attributes:
        nodes (List[FederatedNode]): The participating nodes
        aggregator (FederatedAggregator): The model aggregator
        global_model (Any): The current global model
        global_metadata (Dict[str, Any]): Metadata for the global model
        weaver (AspectWeover): The aspect weaver for the coordinator
        config (Dict[str, Any]): Configuration for the federated learning process
    """
    nodes: List[FederatedNode]
    aggregator: FederatedAggregator
    global_model: Any
    global_metadata: Dict[str, Any]
    weaver: AspectWeaver
    config: Dict[str, Any]
    
    def __init__(
        self, 
        nodes: Optional[List[FederatedNode]] = None,
        aggregator: Optional[FederatedAggregator] = None,
        global_model: Any = None, 
        global_metadata: Optional[Dict[str, Any]] = None,
        weaver: Optional[AspectWeaver] = None,
        config: Optional[Dict[str, Any]] = None
    ):
        """
        Initialize a new federated learning coordinator.
        
        Args:
            nodes: The participating nodes
            aggregator: The model aggregator
            global_model: The initial global model
            global_metadata: Metadata for the global model
            weaver: The aspect weaver for the coordinator
            config: Configuration for the federated learning process
        """
        self.nodes = nodes or []
        self.aggregator = aggregator or FederatedAggregator()
        self.global_model = global_model
        self.global_metadata = global_metadata or {}
        self.weaver = weaver or AspectWeaver()
        self.config = config or {}
    
    def create_join_point(
        self, 
        phase: str, 
        event: str, 
        context: Dict[str, Any] = None, 
        metadata: Dict[str, Any] = None
    ) -> JoinPoint:
        """
        Create a join point for the coordinator.
        
        Args:
            phase: The phase of the federated learning process
            event: The specific event within the phase
            context: Contextual information about the join point
            metadata: Additional metadata associated with the join point
            
        Returns:
            JoinPoint: The created join point
        """
        # Merge global metadata with join point metadata
        merged_metadata = {**self.global_metadata, **(metadata or {})}
        
        # Add coordinator identifier to context
        merged_context = {**(context or {}), "component": "coordinator"}
        
        return JoinPoint(phase, event, merged_context, merged_metadata)
    
    def execute_with_aspects(
        self, 
        phase: str, 
        event: str, 
        context: Dict[str, Any], 
        metadata: Dict[str, Any] = None
    ) -> Dict[str, Any]:
        """
        Execute a phase with aspect weaving.
        
        Args:
            phase: The phase of the federated learning process
            event: The specific event within the phase
            context: The execution context
            metadata: Additional metadata for the join point
            
        Returns:
            Dict[str, Any]: The potentially modified context after aspect weaving
        """
        join_point = self.create_join_point(phase, event, context, metadata)
        return self.weaver.weave(join_point, context)
    
    def add_node(self, node: FederatedNode) -> None:
        """
        Add a node to the federation.
        
        Args:
            node: The node to add
        """
        self.nodes.append(node)
        logger.info(f"Added node {node.node_id} to federation")
    
    def train_round(self) -> None:
        """
        Execute one round of federated training.
        """
        # Create initial context
        context = {
            "global_model": self.global_model,
            "global_metadata": self.global_metadata,
            "config": self.config,
            "round": self.config.get("current_round", 0)
        }
        
        # Before round join point
        context = self.execute_with_aspects(
            phase="round",
            event="before_round",
            context=context
        )
        
        # Train on each node
        local_models = []
        local_metadata = []
        
        for node in self.nodes:
            local_model = node.train(self.global_model, self.config)
            local_models.append(local_model)
            local_metadata.append(node.metadata)
        
        # Aggregate models
        weights = [1.0 / len(self.nodes)] * len(self.nodes)  # Equal weights for simplicity
        global_model, provenance = self.aggregator.aggregate(local_models, weights, local_metadata)
        
        # Update global model and metadata
        self.global_model = global_model
        self.global_metadata.update(provenance)
        
        # After round join point
        context.update({
            "global_model": self.global_model,
            "global_metadata": self.global_metadata,
            "local_models": local_models,
            "local_metadata": local_metadata
        })
        
        context = self.execute_with_aspects(
            phase="round",
            event="after_round",
            context=context
        )
        
        # Update round counter
        self.config["current_round"] = self.config.get("current_round", 0) + 1
        
        logger.info(f"Completed training round {self.config['current_round']}")
    
    def train(self, num_rounds: int) -> Any:
        """
        Execute multiple rounds of federated training.
        
        Args:
            num_rounds: The number of rounds to train for
            
        Returns:
            Any: The final global model
        """
        # Create initial context
        context = {
            "global_model": self.global_model,
            "global_metadata": self.global_metadata,
            "config": self.config,
            "num_rounds": num_rounds
        }
        
        # Before training join point
        context = self.execute_with_aspects(
            phase="training",
            event="before_training",
            context=context
        )
        
        # Execute training rounds
        for _ in range(num_rounds):
            self.train_round()
        
        # After training join point
        context.update({
            "global_model": self.global_model,
            "global_metadata": self.global_metadata
        })
        
        context = self.execute_with_aspects(
            phase="training",
            event="after_training",
            context=context
        )
        
        return self.global_model
