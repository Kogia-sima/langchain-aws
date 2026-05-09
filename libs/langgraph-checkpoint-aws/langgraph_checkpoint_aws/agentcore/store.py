"""
AgentCore Memory Store implementation following BaseStore pattern.

This implementation uses the ops pattern and batch function handlers,
directly calling the AgentCore Memory API for create_event and retrieve_memory_records.
"""

import logging
import uuid
from collections.abc import Iterable
from datetime import datetime, timezone
from typing import Any

import boto3
from botocore.config import Config
from botocore.exceptions import ClientError
from langchain_core.messages import (
    AIMessage,
    BaseMessage,
    HumanMessage,
    SystemMessage,
    ToolMessage,
)
from langgraph.store.base import (
    BaseStore,
    GetOp,
    Item,
    ListNamespacesOp,
    Op,
    PutOp,
    Result,
    SearchItem,
    SearchOp,
)

from langgraph_checkpoint_aws.agentcore.helpers import (
    convert_langchain_messages_to_event_messages,
)

logger = logging.getLogger(__name__)

# Metadata key used to round-trip the user-provided `op.key` through AgentCore.
# AgentCore's `create_event` API does not accept a caller-chosen event id, so we
# stash the store key in the event's `metadata` map and look events up by it
# on `get`. Per the CreateEvent API, `metadata` values are tagged unions of
# shape `{"stringValue": <str>}`.
_STORE_KEY_METADATA_KEY = "langgraph_store_key"


class AgentCoreMemoryStore(BaseStore):
    """
    AgentCore Memory Store implementation using BaseStore pattern.

    This store saves chat messages as conversational events in AgentCore Memory
    and retrieves processed memories through semantic search. The embedding and
    memory processing happens automatically in the AgentCore Memory service.

    Args:
        memory_id: The AgentCore Memory resource ID
        **boto3_kwargs: Additional arguments passed to boto3.client()

    Example:
        ```python
        store = AgentCoreMemoryStore(
            memory_id="memory_abc123",
            region_name="us-west-2"
        )

        # Store a message
        from langchain_core.messages import HumanMessage
        store.put(("user123", "session456"), "msg1", {
            "message": HumanMessage("I love coffee")
        })

        # Search for processed memories
        results = store.search(("facts", "user123"), query="user preferences")
        ```
    """

    supports_ttl: bool = False
    ttl_config = None

    def __init__(self, *, memory_id: str, **boto3_kwargs: Any):
        self.memory_id = memory_id

        config = Config(
            user_agent_extra="x-client-framework:langgraph_agentcore_memory_store",
            retries={"max_attempts": 4, "mode": "adaptive"},
        )
        self.client = boto3.client("bedrock-agentcore", config=config, **boto3_kwargs)

    def batch(self, ops: Iterable[Op]) -> list[Result]:
        """Execute multiple operations in a single batch."""
        results: list[Result] = []

        for op in ops:
            if isinstance(op, PutOp):
                self._handle_put(op)
                results.append(None)
            elif isinstance(op, SearchOp):
                result = self._handle_search(op)
                results.append(result)
            elif isinstance(op, GetOp):
                result = self._handle_get(op)
                results.append(result)
            elif isinstance(op, ListNamespacesOp):
                # ListNamespacesOp not supported for AgentCore Memory
                results.append([])
            else:
                raise ValueError(f"Unknown operation type: {type(op)}")

        return results

    async def abatch(self, ops: Iterable[Op]) -> list[Result]:
        """Execute multiple operations asynchronously (not implemented)."""
        raise NotImplementedError(
            "AgentCore Memory client does not support async operations yet"
        )

    def _handle_put(self, op: PutOp) -> None:
        """Handle PutOp by creating conversational events in AgentCore Memory."""
        if op.value is None:
            # TODO: Delete operation support - need to figure out if we are deleting events or records # noqa: E501
            logger.warning("Delete operations not supported in AgentCore Memory")
            return

        message = op.value.get("message")
        if not isinstance(message, BaseMessage):
            raise ValueError(
                "Value must contain a 'message' key with a BaseMessage object"
            )

        # Convert namespace tuple to actor_id and session_id
        if len(op.namespace) != 2:
            raise ValueError("Namespace must be a tuple of (actor_id, session_id)")

        actor_id, session_id = op.namespace
        event_messages = convert_langchain_messages_to_event_messages([message])

        if not event_messages:
            logger.warning(
                f"No valid event messages to create for message type: {message.type}"
            )
            return

        conversational_payloads = []
        for text, role in event_messages:
            conversational_payloads.append(
                {"conversational": {"content": {"text": text}, "role": role}}
            )

        self.client.create_event(
            memoryId=self.memory_id,
            actorId=actor_id,
            sessionId=session_id,
            eventTimestamp=datetime.now(timezone.utc),
            payload=conversational_payloads,
            metadata={_STORE_KEY_METADATA_KEY: {"stringValue": op.key}},
        )
        logger.debug(f"Created event for message in namespace {op.namespace}")

    def _handle_get(self, op: GetOp) -> Result:
        """Handle GetOp by listing events in the namespace and matching `op.key`.

        Events stored via `_handle_put` carry the user-provided key in their
        metadata (see `_STORE_KEY_METADATA_KEY`). We page through events for the
        (actor_id, session_id) namespace and return the most recent event whose
        metadata key matches.
        """
        if len(op.namespace) != 2:
            raise ValueError("Namespace must be a tuple of (actor_id, session_id)")

        actor_id, session_id = op.namespace

        try:
            events = self._list_all_events(actor_id, session_id)
        except ClientError as e:
            error_code = e.response["Error"]["Code"]
            if error_code == "ResourceNotFoundException":
                return None
            logger.error(f"Failed to list events: {e}")
            raise

        matched_events = [
            event for event in events if self._event_store_key(event) == op.key
        ]
        if not matched_events:
            return None

        # If the same key was put multiple times, return the most recent event.
        latest_event = max(
            matched_events,
            key=lambda event: event.get(
                "eventTimestamp", datetime.min.replace(tzinfo=timezone.utc)
            ),
        )
        return self._convert_event_to_item(latest_event, op.namespace, op.key)

    def _list_all_events(self, actor_id: str, session_id: str) -> list[dict[str, Any]]:
        """Page through every event for the given (actor_id, session_id)."""
        events: list[dict[str, Any]] = []
        next_token: str | None = None

        while True:
            params: dict[str, Any] = {
                "memoryId": self.memory_id,
                "actorId": actor_id,
                "sessionId": session_id,
                "maxResults": 100,
                "includePayloads": True,
            }
            if next_token:
                params["nextToken"] = next_token

            response = self.client.list_events(**params)
            events.extend(response.get("events", []))

            next_token = response.get("nextToken")
            if not next_token:
                break

        return events

    @staticmethod
    def _event_store_key(event: dict[str, Any]) -> str | None:
        """Extract the user-provided store key from an event's metadata.

        AgentCore returns metadata values as tagged unions of shape
        `{"stringValue": <str>}`, so unwrap the inner `stringValue` here.
        """
        entry = (event.get("metadata") or {}).get(_STORE_KEY_METADATA_KEY)
        if isinstance(entry, dict):
            return entry.get("stringValue")
        return None

    def _convert_event_to_item(
        self, event: dict[str, Any], namespace: tuple[str, ...], key: str
    ) -> Item:
        """Convert an AgentCore event back into a Store `Item`."""
        message = self._extract_message_from_event_payload(event.get("payload") or [])

        timestamp = event.get("eventTimestamp")
        if isinstance(timestamp, str):
            try:
                timestamp = datetime.fromisoformat(timestamp.replace("Z", "+00:00"))
            except (ValueError, AttributeError):
                timestamp = datetime.now(timezone.utc)
        elif timestamp is None:
            timestamp = datetime.now(timezone.utc)

        value: dict[str, Any] = {}
        if message is not None:
            value["message"] = message

        return Item(
            namespace=namespace,
            key=key,
            value=value,
            created_at=timestamp,
            updated_at=timestamp,
        )

    def _extract_message_from_event_payload(
        self, payload: list[dict[str, Any]]
    ) -> BaseMessage | None:
        """Reconstruct a `BaseMessage` from the first conversational payload entry."""
        for item in payload:
            conversational = item.get("conversational")
            if not conversational:
                continue
            text = (conversational.get("content") or {}).get("text", "")
            role = conversational.get("role")
            message = self._reconstruct_message(text, role)
            if message is not None:
                return message
        return None

    @staticmethod
    def _reconstruct_message(text: str, role: str | None) -> BaseMessage | None:
        """Map AgentCore conversational roles back to LangChain message classes.

        The original `tool_call_id` is not preserved on the wire (the
        conversational payload only carries text + role), so reconstructed
        `ToolMessage`s use an empty `tool_call_id`.
        """
        if role == "USER":
            return HumanMessage(content=text)
        if role == "ASSISTANT":
            return AIMessage(content=text)
        if role == "TOOL":
            return ToolMessage(content=text, tool_call_id="")
        if role == "OTHER":
            return SystemMessage(content=text)
        return None

    def _handle_search(self, op: SearchOp) -> Result:
        """Handle SearchOp by retrieving memory records from AgentCore Memory."""
        if not op.query:
            logger.warning("Search requires a query for AgentCore Memory")
            return []

        namespace_str = self._convert_namespace_to_string(op.namespace_prefix)

        search_criteria = {"searchQuery": op.query, "topK": op.limit}

        response = self.client.retrieve_memory_records(
            memoryId=self.memory_id,
            namespace=namespace_str,
            searchCriteria=search_criteria,
            maxResults=op.limit,
        )

        memory_records = response.get("memoryRecordSummaries", [])
        return self._convert_memory_records_to_search_items(
            memory_records, op.namespace_prefix
        )

    def _convert_namespace_to_string(self, namespace_tuple: tuple[str, ...]) -> str:
        """Convert namespace tuple to AgentCore namespace string."""
        if not isinstance(namespace_tuple, tuple):
            raise TypeError("namespace_tuple must be a tuple")
        if not namespace_tuple:
            return "/"
        return "/" + "/".join(namespace_tuple)

    def _convert_memory_records_to_search_items(
        self, memory_records: list, namespace: tuple[str, ...]
    ) -> list[SearchItem]:
        """Convert AgentCore memory records to SearchItem objects."""
        results = []

        for record in memory_records:
            content = record.get("content", {})
            text = (
                content.get("text", "") if isinstance(content, dict) else str(content)
            )

            memory_record_id = record.get("memoryRecordId", str(uuid.uuid4()))
            score = record.get("score")
            created_at = record.get("createdAt")

            if isinstance(created_at, str):
                try:
                    created_at = datetime.fromisoformat(
                        created_at.replace("Z", "+00:00")
                    )
                except (ValueError, AttributeError):
                    created_at = datetime.now(timezone.utc)
            elif created_at is None:
                created_at = datetime.now(timezone.utc)

            search_item = SearchItem(
                namespace=namespace,
                key=memory_record_id,
                value={
                    "content": text,
                    "memory_strategy_id": record.get("memoryStrategyId"),
                    "namespaces": record.get("namespaces", []),
                },
                created_at=created_at,
                updated_at=created_at,  # Memory records are not updated
                score=float(score) if score is not None else None,
            )
            results.append(search_item)

        return results
