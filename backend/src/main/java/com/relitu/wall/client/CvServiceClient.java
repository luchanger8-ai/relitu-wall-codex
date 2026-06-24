package com.relitu.wall.client;

import com.relitu.wall.dto.WallResult;
import org.springframework.beans.factory.annotation.Value;
import org.springframework.core.io.ByteArrayResource;
import org.springframework.http.MediaType;
import org.springframework.http.client.MultipartBodyBuilder;
import org.springframework.stereotype.Component;
import org.springframework.web.reactive.function.BodyInserters;
import org.springframework.web.reactive.function.client.WebClient;
import org.springframework.web.reactive.function.client.WebClientResponseException;

import java.time.Duration;

/** 调用 Python CV 微服务（/detect、/health）。 */
@Component
public class CvServiceClient {

    private final WebClient webClient;

    public CvServiceClient(@Value("${cv-service.url}") String baseUrl,
                           WebClient.Builder builder) {
        this.webClient = builder
                .baseUrl(baseUrl)
                // 识别可能较慢，放宽内存上限以接收较大 JSON
                .codecs(c -> c.defaultCodecs().maxInMemorySize(16 * 1024 * 1024))
                .build();
    }

    /** 把上传文件转发给 Python /detect，返回解析后的识别结果。 */
    public WallResult detect(byte[] fileBytes, String filename, int minLineLength) {
        MultipartBodyBuilder body = new MultipartBodyBuilder();
        body.part("file", new ByteArrayResource(fileBytes) {
            @Override
            public String getFilename() {
                return filename; // 保留扩展名，Python 侧据此区分图片/PDF
            }
        }).contentType(MediaType.APPLICATION_OCTET_STREAM);
        body.part("min_line_length", String.valueOf(minLineLength));

        try {
            return webClient.post()
                    .uri("/detect")
                    .contentType(MediaType.MULTIPART_FORM_DATA)
                    .body(BodyInserters.fromMultipartData(body.build()))
                    .retrieve()
                    .bodyToMono(WallResult.class)
                    .timeout(Duration.ofSeconds(120))
                    .block();
        } catch (WebClientResponseException e) {
            throw new CvServiceException(
                    "识别服务返回错误: " + e.getStatusCode() + " " + e.getResponseBodyAsString(), e);
        } catch (Exception e) {
            throw new CvServiceException("无法连接识别服务，请确认 Python 服务已启动: " + e.getMessage(), e);
        }
    }

    /** 识别服务相关异常。 */
    public static class CvServiceException extends RuntimeException {
        public CvServiceException(String message, Throwable cause) {
            super(message, cause);
        }
    }
}
