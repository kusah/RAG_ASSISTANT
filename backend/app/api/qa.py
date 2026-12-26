import logging

from fastapi import (
    APIRouter,
    Depends,
    HTTPException,
    status,
)

from sqlalchemy.orm import Session

from app.auth.dependencies import get_current_user
from app.database.database import get_db
from app.models.user import User

from app.schemas.verified_qa import (
    VerifiedQARequest,
    VerifiedQAResponse,
)

from app.services.verified_qa_service import (
    answer_question,
)

from app.services.retrieval_authorization_service import (
    DocumentAccessError,
)

from app.services.llm_provider import (
    LLMError,
    LLMConfigurationError,
    LLMAuthenticationError,
    LLMRateLimitError,
    LLMTimeoutError,
    LLMConnectionError,
    LLMResponseError,
)

from app.services.extractive_answer_service import (
    ExtractiveAnswerError,
)

from app.services.nli_provider import (
    NLIProviderError,
)


logger = logging.getLogger(__name__)


router = APIRouter(
    prefix="/qa",
    tags=["Verified QA"],
)


@router.post(
    "/ask",
    response_model=VerifiedQAResponse,
    status_code=status.HTTP_200_OK,
)
def ask_question(
    request: VerifiedQARequest,
    db: Session = Depends(get_db),
    current_user: User = Depends(get_current_user),
) -> VerifiedQAResponse:

    try:

        return answer_question(
            db=db,
            query=request.query,
            user_id=current_user.id,
            document_id=request.document_id,
            top_k=request.top_k,
            candidate_k=request.candidate_k,
            rerank_k=request.rerank_k,
            context_aware=request.context_aware,
            enable_conflict_analysis=(
                request.enable_conflict_analysis
            ),
            answer_mode=request.answer_mode,
        )

    except DocumentAccessError as exc:

        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Document is unavailable.",
        ) from exc

    except LLMTimeoutError as exc:

        logger.warning(
            "QA answer provider timed out."
        )

        raise HTTPException(
            status_code=status.HTTP_504_GATEWAY_TIMEOUT,
            detail="Answer generation timed out.",
        ) from exc

    except (
        LLMConfigurationError,
        LLMAuthenticationError,
        LLMRateLimitError,
        LLMConnectionError,
    ) as exc:

        logger.warning(
            "QA answer provider unavailable: %s",
            type(exc).__name__,
        )

        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Answer generation service is unavailable.",
        ) from exc

    except LLMResponseError as exc:

        logger.warning(
            "Invalid answer provider response."
        )

        raise HTTPException(
            status_code=status.HTTP_502_BAD_GATEWAY,
            detail="Invalid answer provider response.",
        ) from exc

    except LLMError as exc:

        logger.warning(
            "QA answer provider failed."
        )

        raise HTTPException(
            status_code=status.HTTP_502_BAD_GATEWAY,
            detail="Answer generation failed.",
        ) from exc

    except (
        ExtractiveAnswerError,
        NLIProviderError,
    ) as exc:

        logger.warning(
            "Local QA inference failed: %s",
            type(exc).__name__,
        )

        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Local inference service is unavailable.",
        ) from exc

    except Exception as exc:

        logger.error(
            "Unexpected QA pipeline failure: %s",
            type(exc).__name__,
        )

        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Question processing failed.",
        ) from exc