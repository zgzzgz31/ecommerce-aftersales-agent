"""Re-export the model-free topic wire contract."""

from app.topics.schemas import (TopicClassificationRequest,
                                TopicClassificationResponse, TopicInput,
                                TopicPrediction)

__all__ = ["TopicClassificationRequest", "TopicClassificationResponse",
           "TopicInput", "TopicPrediction"]
