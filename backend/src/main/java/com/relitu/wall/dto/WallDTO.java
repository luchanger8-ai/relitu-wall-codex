package com.relitu.wall.dto;

/** 单段墙体。type 取值：outer_wall / inner_wall。 */
public record WallDTO(
        String id,
        String type,
        PointDTO start,
        PointDTO end,
        int thickness
) {
}
