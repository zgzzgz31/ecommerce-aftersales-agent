"""Request-local intent propagation for the installed Langfuse SDK v3 adapter.

The v4 server reads observation attributes, so updating only the legacy trace
cannot correct a root span that started before intent classification.
"""

import logging

logger = logging.getLogger(__name__)


class IntentCallbackMixin:
    def configure_intent(self, session_id, intent):
        self._intent_session_id = str(session_id)
        self._classified_intent = intent

    def set_classified_intent(self, intent, session_id):
        self.configure_intent(session_id, intent)
        # Root and classifier are still active here. Already finished history
        # nodes retain their original metadata; reporting uses the final intent.
        for observation in list(getattr(self, 'runs', {}).values()):
            self._sync_intent(observation)

    def _sync_intent(self, observation):
        intent = getattr(self, '_classified_intent', 'pending')
        try:
            observation.update(metadata={'intent': intent})
            observation.update_trace(
                session_id=getattr(self, '_intent_session_id', 'unknown'),
                metadata={'intent': intent}, tags=[f'intent:{intent}'],
            )
        except Exception as exc:
            logger.warning('langfuse_intent_sync_failed error_type=%s', type(exc).__name__)

    # This single SDK v3 extension point covers chains, tools, retrievers and
    # generations without replacing the SDK's context/stream management.
    def _attach_observation(self, run_id, observation):
        super()._attach_observation(run_id, observation)
        self._sync_intent(observation)
