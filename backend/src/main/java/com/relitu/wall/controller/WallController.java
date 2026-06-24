package com.relitu.wall.controller;

import com.relitu.wall.client.CvServiceClient;
import com.relitu.wall.dto.WallResult;
import com.relitu.wall.service.WallDetectService;
import org.springframework.http.HttpStatus;
import org.springframework.http.ResponseEntity;
import org.springframework.web.bind.annotation.*;
import org.springframework.web.multipart.MultipartFile;

import java.io.IOException;
import java.util.Map;

/** 墙体识别 REST 接口。 */
@RestController
@RequestMapping("/api/walls")
public class WallController {

    private final WallDetectService service;

    public WallController(WallDetectService service) {
        this.service = service;
    }

    /** 上传图纸（png/jpg/pdf），返回墙体识别结果 JSON。 */
    @PostMapping(value = "/detect", consumes = "multipart/form-data")
    public WallResult detect(
            @RequestParam("file") MultipartFile file,
            @RequestParam(value = "minLineLength", defaultValue = "40") int minLineLength
    ) throws IOException {
        return service.detect(file, minLineLength);
    }

    // ---- 异常处理：返回结构化错误，前端可直接提示 ----

    @ExceptionHandler(IllegalArgumentException.class)
    public ResponseEntity<Map<String, String>> handleBadRequest(IllegalArgumentException e) {
        return ResponseEntity.status(HttpStatus.BAD_REQUEST)
                .body(Map.of("error", e.getMessage()));
    }

    @ExceptionHandler(CvServiceClient.CvServiceException.class)
    public ResponseEntity<Map<String, String>> handleCvError(CvServiceClient.CvServiceException e) {
        return ResponseEntity.status(HttpStatus.BAD_GATEWAY)
                .body(Map.of("error", e.getMessage()));
    }
}
