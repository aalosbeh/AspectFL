"""
AspectFL Provenance Tracking Module

This module implements the provenance-aware aggregation algorithm and related utilities
for tracking data and model lineage in federated learning workflows.
"""

import logging
import time
import uuid
import json
from typing import Dict, Any, List, Optional, Tuple, Union

from aspectfl.core.base import Advice, Pointcut, Aspect

# Configure logging
logger = logging.getLogger(__name__)


class ProvenanceRecord:
    """
    Represents a provenance record for data or models in federated learning.
    
    Attributes:
        id (str): Unique identifier for the provenance record
        timestamp (float): Creation timestamp
        source (str): Source of the data or model
        dependencies (List[str]): IDs of dependent provenance records
        metadata (Dict[str, Any]): Additional metadata
    """
    
    def __init__(
        self,
        source: str,
        dependencies: List[str] = None,
        metadata: Dict[str, Any] = None,
        record_id: str = None,
        timestamp: float = None
    ):
        """
        Initialize a new provenance record.
        
        Args:
            source: Source of the data or model
            dependencies: IDs of dependent provenance records
            metadata: Additional metadata
            record_id: Optional unique identifier (generated if not provided)
            timestamp: Optional creation timestamp (current time if not provided)
        """
        self.id = record_id or str(uuid.uuid4())
        self.timestamp = timestamp or time.time()
        self.source = source
        self.dependencies = dependencies or []
        self.metadata = metadata or {}
    
    def to_dict(self) -> Dict[str, Any]:
        """
        Convert the provenance record to a dictionary.
        
        Returns:
            Dict[str, Any]: Dictionary representation of the provenance record
        """
        return {
            "id": self.id,
            "timestamp": self.timestamp,
            "source": self.source,
            "dependencies": self.dependencies,
            "metadata": self.metadata
        }
    
    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> 'ProvenanceRecord':
        """
        Create a provenance record from a dictionary.
        
        Args:
            data: Dictionary representation of a provenance record
            
        Returns:
            ProvenanceRecord: The created provenance record
        """
        return cls(
            source=data["source"],
            dependencies=data["dependencies"],
            metadata=data["metadata"],
            record_id=data["id"],
            timestamp=data["timestamp"]
        )
    
    def add_dependency(self, dependency_id: str) -> None:
        """
        Add a dependency to the provenance record.
        
        Args:
            dependency_id: ID of the dependent provenance record
        """
        if dependency_id not in self.dependencies:
            self.dependencies.append(dependency_id)
    
    def update_metadata(self, metadata: Dict[str, Any]) -> None:
        """
        Update the metadata of the provenance record.
        
        Args:
            metadata: New metadata to merge with existing metadata
        """
        self.metadata.update(metadata)


class ProvenanceGraph:
    """
    Represents a graph of provenance records for tracking data and model lineage.
    
    Attributes:
        records (Dict[str, ProvenanceRecord]): Dictionary of provenance records by ID
    """
    
    def __init__(self, records: Dict[str, ProvenanceRecord] = None):
        """
        Initialize a new provenance graph.
        
        Args:
            records: Optional dictionary of initial provenance records
        """
        self.records = records or {}
    
    def add_record(self, record: ProvenanceRecord) -> str:
        """
        Add a provenance record to the graph.
        
        Args:
            record: The provenance record to add
            
        Returns:
            str: The ID of the added record
        """
        self.records[record.id] = record
        return record.id
    
    def get_record(self, record_id: str) -> Optional[ProvenanceRecord]:
        """
        Get a provenance record by ID.
        
        Args:
            record_id: The ID of the record to get
            
        Returns:
            Optional[ProvenanceRecord]: The provenance record, or None if not found
        """
        return self.records.get(record_id)
    
    def get_dependencies(self, record_id: str, recursive: bool = False) -> List[ProvenanceRecord]:
        """
        Get the dependencies of a provenance record.
        
        Args:
            record_id: The ID of the record
            recursive: Whether to include indirect dependencies
            
        Returns:
            List[ProvenanceRecord]: The dependencies of the record
        """
        record = self.get_record(record_id)
        if not record:
            return []
        
        dependencies = [self.get_record(dep_id) for dep_id in record.dependencies if dep_id in self.records]
        
        if recursive:
            for dep in list(dependencies):  # Create a copy to avoid modifying during iteration
                dependencies.extend(self.get_dependencies(dep.id, recursive=True))
        
        return dependencies
    
    def to_dict(self) -> Dict[str, Dict[str, Any]]:
        """
        Convert the provenance graph to a dictionary.
        
        Returns:
            Dict[str, Dict[str, Any]]: Dictionary representation of the provenance graph
        """
        return {record_id: record.to_dict() for record_id, record in self.records.items()}
    
    @classmethod
    def from_dict(cls, data: Dict[str, Dict[str, Any]]) -> 'ProvenanceGraph':
        """
        Create a provenance graph from a dictionary.
        
        Args:
            data: Dictionary representation of a provenance graph
            
        Returns:
            ProvenanceGraph: The created provenance graph
        """
        records = {record_id: ProvenanceRecord.from_dict(record_data) for record_id, record_data in data.items()}
        return cls(records=records)
    
    def merge(self, other: 'ProvenanceGraph') -> None:
        """
        Merge another provenance graph into this one.
        
        Args:
            other: The provenance graph to merge
        """
        for record_id, record in other.records.items():
            if record_id in self.records:
                # Merge dependencies and metadata of existing records
                existing_record = self.records[record_id]
                for dep_id in record.dependencies:
                    existing_record.add_dependency(dep_id)
                existing_record.update_metadata(record.metadata)
            else:
                # Add new records
                self.records[record_id] = record


class ProvenanceTrackingAdvice(Advice):
    """
    Advice that tracks provenance information in federated learning workflows.
    
    This advice creates and updates provenance records for data and models,
    building a comprehensive lineage graph.
    """
    
    def __init__(
        self,
        provenance_graph: ProvenanceGraph = None,
        name: str = None,
        priority: int = 50
    ):
        """
        Initialize a new provenance tracking advice.
        
        Args:
            provenance_graph: Optional existing provenance graph
            name: Optional name for the advice
            priority: Priority of the advice
        """
        super().__init__(name=name or "ProvenanceTracking", priority=priority)
        self.provenance_graph = provenance_graph or ProvenanceGraph()
    
    def apply(self, join_point: 'JoinPoint', context: Dict[str, Any]) -> Dict[str, Any]:
        """
        Track provenance at the given join point.
        
        Args:
            join_point: The join point where the advice is being applied
            context: The execution context
            
        Returns:
            Dict[str, Any]: The potentially modified context
        """
        # Extract relevant information from context
        phase = join_point.phase
        event = join_point.event
        node_id = join_point.context.get("node_id")
        component = join_point.context.get("component")
        
        # Create source identifier
        source = f"{component or node_id or 'unknown'}:{phase}.{event}"
        
        # Track provenance based on the phase and event
        if phase == "training" and event == "after_training":
            # Track provenance for local model training
            local_model_prov = self._track_local_model_training(source, context)
            context["provenance"] = {"model": local_model_prov.id}
            
        elif phase == "aggregation" and event == "after_aggregation":
            # Track provenance for model aggregation
            global_model_prov = self._track_model_aggregation(source, context)
            context["provenance"] = {"model": global_model_prov.id}
        
        # Add provenance graph to context
        context["provenance_graph"] = self.provenance_graph
        
        return context
    
    def _track_local_model_training(self, source: str, context: Dict[str, Any]) -> ProvenanceRecord:
        """
        Track provenance for local model training.
        
        Args:
            source: Source identifier
            context: The execution context
            
        Returns:
            ProvenanceRecord: The created provenance record
        """
        # Extract relevant information
        data_prov_id = context.get("data_provenance")
        global_model_prov_id = context.get("global_model_provenance")
        
        # Create dependencies list
        dependencies = []
        if data_prov_id:
            dependencies.append(data_prov_id)
        if global_model_prov_id:
            dependencies.append(global_model_prov_id)
        
        # Create metadata
        metadata = {
            "operation": "local_training",
            "parameters": context.get("config", {}),
            "timestamp": time.time()
        }
        
        # Create provenance record
        record = ProvenanceRecord(
            source=source,
            dependencies=dependencies,
            metadata=metadata
        )
        
        # Add to provenance graph
        self.provenance_graph.add_record(record)
        
        return record
    
    def _track_model_aggregation(self, source: str, context: Dict[str, Any]) -> ProvenanceRecord:
        """
        Track provenance for model aggregation.
        
        Args:
            source: Source identifier
            context: The execution context
            
        Returns:
            ProvenanceRecord: The created provenance record
        """
        # Extract relevant information
        local_models_prov = context.get("local_models_provenance", [])
        
        # Create metadata
        metadata = {
            "operation": "model_aggregation",
            "aggregation_method": context.get("aggregation_method", "fedavg"),
            "num_models": len(local_models_prov),
            "timestamp": time.time()
        }
        
        # Create provenance record
        record = ProvenanceRecord(
            source=source,
            dependencies=local_models_prov,
            metadata=metadata
        )
        
        # Add to provenance graph
        self.provenance_graph.add_record(record)
        
        return record


class ProvenanceAwareAggregation(Advice):
    """
    Advice that implements provenance-aware aggregation for federated learning.
    
    This advice extends standard federated aggregation algorithms to preserve
    provenance information during model aggregation.
    """
    
    def __init__(
        self,
        aggregation_method: str = "fedavg",
        name: str = None,
        priority: int = 60
    ):
        """
        Initialize a new provenance-aware aggregation advice.
        
        Args:
            aggregation_method: The aggregation method to use
            name: Optional name for the advice
            priority: Priority of the advice
        """
        super().__init__(name=name or "ProvenanceAwareAggregation", priority=priority)
        self.aggregation_method = aggregation_method
    
    def apply(self, join_point: 'JoinPoint', context: Dict[str, Any]) -> Dict[str, Any]:
        """
        Perform provenance-aware aggregation at the given join point.
        
        Args:
            join_point: The join point where the advice is being applied
            context: The execution context
            
        Returns:
            Dict[str, Any]: The potentially modified context
        """
        # Only apply during aggregation
        if join_point.phase != "aggregation" or join_point.event != "before_aggregation":
            return context
        
        # Extract relevant information
        local_models = context.get("local_models", [])
        weights = context.get("weights", [1.0 / len(local_models)] * len(local_models) if local_models else [])
        metadata_list = context.get("metadata_list", [{}] * len(local_models))
        
        # Extract provenance information
        local_models_provenance = []
        for metadata in metadata_list:
            prov_id = metadata.get("provenance", {}).get("model")
            if prov_id:
                local_models_provenance.append(prov_id)
            else:
                # Create a placeholder provenance record if none exists
                record = ProvenanceRecord(
                    source="unknown",
                    metadata={"operation": "unknown"}
                )
                provenance_graph = context.get("provenance_graph")
                if provenance_graph:
                    prov_id = provenance_graph.add_record(record)
                    local_models_provenance.append(prov_id)
        
        # Store provenance information in context
        context["local_models_provenance"] = local_models_provenance
        context["aggregation_method"] = self.aggregation_method
        
        # Perform the actual aggregation (in a real implementation)
        # For now, we'll just simulate it
        if local_models:
            # In a real implementation, this would aggregate the models based on the method
            global_model = "aggregated_model"
            context["global_model"] = global_model
        
        return context


# Pre-defined aspects for provenance tracking

def create_provenance_tracking_aspect(
    provenance_graph: ProvenanceGraph = None,
    phase_pattern: str = "*",
    event_pattern: str = "after_*"  # Track provenance after operations
) -> Aspect:
    """
    Create an aspect for tracking provenance.
    
    Args:
        provenance_graph: Optional existing provenance graph
        phase_pattern: Pattern to match the phase
        event_pattern: Pattern to match the event
        
    Returns:
        Aspect: The created aspect
    """
    advice = ProvenanceTrackingAdvice(
        provenance_graph=provenance_graph
    )
    
    pointcut = Pointcut(
        phase_pattern=phase_pattern,
        event_pattern=event_pattern
    )
    
    return Aspect(
        pointcut=pointcut,
        advice=advice,
        name="ProvenanceTrackingAspect"
    )


def create_provenance_aware_aggregation_aspect(
    aggregation_method: str = "fedavg",
    phase_pattern: str = "aggregation",
    event_pattern: str = "before_aggregation"  # Apply during aggregation
) -> Aspect:
    """
    Create an aspect for provenance-aware aggregation.
    
    Args:
        aggregation_method: The aggregation method to use
        phase_pattern: Pattern to match the phase
        event_pattern: Pattern to match the event
        
    Returns:
        Aspect: The created aspect
    """
    advice = ProvenanceAwareAggregation(
        aggregation_method=aggregation_method
    )
    
    pointcut = Pointcut(
        phase_pattern=phase_pattern,
        event_pattern=event_pattern
    )
    
    return Aspect(
        pointcut=pointcut,
        advice=advice,
        name="ProvenanceAwareAggregationAspect"
    )
