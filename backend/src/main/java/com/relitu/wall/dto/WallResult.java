package com.relitu.wall.dto;

import com.fasterxml.jackson.annotation.JsonProperty;

import java.util.List;

/** 墙体识别结果，结构与 Python 微服务输出一致。 */
public record WallResult(
        List<WallDTO> walls,
        @JsonProperty("image_width") int imageWidth,
        @JsonProperty("image_height") int imageHeight
) {
}
