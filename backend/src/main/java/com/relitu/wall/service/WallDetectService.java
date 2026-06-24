package com.relitu.wall.service;

import com.relitu.wall.client.CvServiceClient;
import com.relitu.wall.dto.WallResult;
import org.springframework.stereotype.Service;
import org.springframework.web.multipart.MultipartFile;

import java.io.IOException;
import java.util.Locale;
import java.util.Set;

/** 墙体识别编排：校验上传文件 → 调用 CV 微服务。 */
@Service
public class WallDetectService {

    private static final Set<String> ALLOWED_EXT =
            Set.of("png", "jpg", "jpeg", "bmp", "pdf", "dwg", "dxf");

    private final CvServiceClient cvClient;

    public WallDetectService(CvServiceClient cvClient) {
        this.cvClient = cvClient;
    }

    public WallResult detect(MultipartFile file, int minLineLength) throws IOException {
        if (file == null || file.isEmpty()) {
            throw new IllegalArgumentException("未收到文件或文件为空");
        }
        String filename = file.getOriginalFilename();
        String ext = extensionOf(filename);
        if (!ALLOWED_EXT.contains(ext)) {
            throw new IllegalArgumentException("不支持的文件类型: " + ext + "，仅支持 " + ALLOWED_EXT);
        }
        return cvClient.detect(file.getBytes(), filename, minLineLength);
    }

    private static String extensionOf(String filename) {
        if (filename == null) {
            return "";
        }
        int dot = filename.lastIndexOf('.');
        return dot < 0 ? "" : filename.substring(dot + 1).toLowerCase(Locale.ROOT);
    }
}
