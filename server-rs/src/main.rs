use std::net::SocketAddr;

use axum::Json;
use axum::Router;
use axum::body::Body;
use axum::http::{HeaderValue, StatusCode, header};
use axum::response::{IntoResponse, Response};
use axum::routing::post;
use deepseek_recipe::anthropic::MessagesRequest;
use deepseek_recipe::openai::{ChatCompletionRequest, ResponsesRequest};
use deepseek_recipe::request::ProtocolRequest;
use deepseek_recipe::response::ProtocolResponse;
use deepseek_recipe::stream::ChunkGenerator;
use serde::{Serialize, de::DeserializeOwned};
use server_rs::{
    ConversionError, ErrorResponse, PreparedResponse, complete_response, conversion_options,
    prepare_converted_response,
};

type ApiError = (StatusCode, Json<ErrorResponse>);

async fn api_handler<T>(Json(req): Json<T>) -> Result<Response, ApiError>
where
    T: ProtocolRequest + DeserializeOwned,
    <<T::Response as ProtocolResponse>::ChunkGenerator as ChunkGenerator>::Chunk: Serialize + Send,
{
    let request = req.convert(conversion_options()).map_err(http_error)?;
    if !request.stream {
        let response = complete_response::<T>(request).await.map_err(http_error)?;
        return Ok(Json(response).into_response());
    }
    prepare_converted_response::<T>(request)
        .await
        .map(sse_response)
        .map_err(http_error)
}

fn http_error(error: ConversionError) -> ApiError {
    let status =
        StatusCode::from_u16(error.status_code()).unwrap_or(StatusCode::INTERNAL_SERVER_ERROR);
    (status, Json(error.into_error_response()))
}

fn sse_response(prepared: PreparedResponse) -> Response {
    let mut response = Response::new(Body::from_stream(prepared.events));
    response.headers_mut().insert(
        header::CONTENT_TYPE,
        HeaderValue::from_static("text/event-stream; charset=utf-8"),
    );
    response
}

#[tokio::main]
async fn main() {
    let addr: SocketAddr = std::env::var("SERVER_ADDR")
        .unwrap_or_else(|_| "127.0.0.1:7777".to_string())
        .parse()
        .expect("invalid SERVER_ADDR");
    let app = Router::new()
        .route(
            "/v1/chat/completions",
            post(api_handler::<ChatCompletionRequest>),
        )
        .route("/v1/responses", post(api_handler::<ResponsesRequest>))
        .route("/v1/messages", post(api_handler::<MessagesRequest>));
    let listener = tokio::net::TcpListener::bind(addr).await.unwrap();
    axum::serve(listener, app).await.unwrap();
}

#[cfg(test)]
mod tests {
    use super::*;
    use axum::body::to_bytes;
    use serde_json::{Value, json};

    #[tokio::test]
    async fn reports_the_resolved_model_in_json_and_sse() {
        for (model, expected) in [
            ("DeepSeek-V4-Pro", "deepseek-v4-pro"),
            ("DeepSeek-V4.1-Flash", "deepseek-flash"),
        ] {
            for stream in [false, true] {
                assert_response_model::<ChatCompletionRequest>(
                    json!({
                        "model": model,
                        "messages": [{"role":"user","content":"Hello"}],
                        "stream": stream,
                    }),
                    expected,
                )
                .await;
                assert_response_model::<ResponsesRequest>(
                    json!({"model": model, "input": "Hello", "stream": stream}),
                    expected,
                )
                .await;
                assert_response_model::<MessagesRequest>(
                    json!({
                        "model": model,
                        "messages": [{"role":"user","content":"Hello"}],
                        "max_tokens": 32,
                        "stream": stream,
                    }),
                    expected,
                )
                .await;
            }
        }
    }

    async fn assert_response_model<T>(request: Value, expected: &str)
    where
        T: ProtocolRequest + DeserializeOwned,
        <<T::Response as ProtocolResponse>::ChunkGenerator as ChunkGenerator>::Chunk:
            Serialize + Send,
    {
        let stream = request["stream"].as_bool().unwrap();
        let request = serde_json::from_value::<T>(request).unwrap();
        let response = api_handler(Json(request)).await.unwrap();
        let body = to_bytes(response.into_body(), 128 * 1024).await.unwrap();

        if !stream {
            let body: Value = serde_json::from_slice(&body).unwrap();
            assert_eq!(body["model"], expected);
            return;
        }

        let body = std::str::from_utf8(&body).unwrap();
        let mut model_fields = 0;
        for line in body.lines() {
            let Some(data) = line.strip_prefix("data: ") else {
                continue;
            };
            if data == "[DONE]" {
                continue;
            }
            let event: Value = serde_json::from_str(data).unwrap();
            for path in ["/model", "/response/model", "/message/model"] {
                if let Some(model) = event.pointer(path) {
                    assert_eq!(model, expected);
                    model_fields += 1;
                }
            }
        }
        assert!(model_fields > 0, "no model field in {body}");
    }
}
