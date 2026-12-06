/*
 * Copyright 2021 The Android Open Source Project
 *
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 *      http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 */

#define ATRACE_TAG ATRACE_TAG_GRAPHICS
#include "BlurFilter.h"
#include <SkBlendMode.h>
#include <SkCanvas.h>
#include <SkColorSpace.h>
#include <SkPaint.h>
#include <SkRRect.h>
#include <SkRuntimeEffect.h>
#include <SkSize.h>
#include <SkString.h>
#include <SkSurface.h>
#include <SkTileMode.h>
#include <android-base/properties.h>
#include <common/ThreadStateCrashLogger.h>
#include <common/trace.h>
#include <log/log.h>

#include <algorithm>
#include <cstdlib>
#include <string>

#include "RuntimeEffectManager.h"

namespace android {
namespace renderengine {
namespace skia {

const SkString kEffectSource_BlurFilter_MixEffect(R"(
    uniform shader blurredInput;
    uniform shader originalInput;
    uniform float mixFactor;
    uniform float in_saturation;
    uniform float in_grain;
    uniform float in_linear;

    half3 applyVibrancy(half3 c, float2 coord) {
        half3 p = max(c, half3(0.0));
        if (in_linear > 0.5) {
            p = sqrt(p);
        }
        half luma = dot(p, half3(0.2126, 0.7152, 0.0722));
        p = mix(half3(luma), p, half3(half(in_saturation)));
        float ign = fract(52.9829189 * fract(dot(coord, float2(0.06711056, 0.00583715))));
        p = max(p + half3(half((ign - 0.5) * in_grain)), half3(0.0));
        if (in_linear > 0.5) {
            p = p * p;
        }
        return p;
    }

    half4 main(float2 xy) {
        half4 c = blurredInput.eval(xy);
        if (mixFactor < 1.0) {
            c = mix(originalInput.eval(xy), c, half(mixFactor));
        }
        return half4(applyVibrancy(c.rgb, xy), 1.0);
    }
)");

float BlurFilter::getDebugFloatProperty(const char* key, float defaultValue) {
    const std::string value = android::base::GetProperty(key, "");
    if (value.empty()) {
        return defaultValue;
    }
    char* end = nullptr;
    const float parsed = std::strtof(value.c_str(), &end);
    return end != value.c_str() ? parsed : defaultValue;
}

static bool isLinearColorSpace(const SkImage& image) {
    const sk_sp<SkColorSpace> colorSpace = image.refColorSpace();
    return colorSpace != nullptr && colorSpace->gammaIsLinear();
}

static SkMatrix getShaderTransform(const SkCanvas* canvas, const SkRect& blurRect,
                                   const float scale, const float zoomScale) {
    // 1. Apply the blur shader matrix, which scales up the blurred surface to its real size
    auto matrix = SkMatrix::Scale(scale, scale);
    // 2. Since the blurred surface has the size of the layer, we align it with the
    // top left corner of the layer position.
    matrix.postConcat(SkMatrix::Translate(blurRect.fLeft, blurRect.fTop));
    // 3. Apply the "zoom" effect as an extra scale + translate around the center of the blur.
    if (zoomScale != 1.0f) {
        matrix.postScale(zoomScale, zoomScale);
        matrix.postTranslate(
                blurRect.width() * (1 - zoomScale) / 2.0f,
                blurRect.height() * (1 - zoomScale) / 2.0f);
    }
    // 4. Finally, apply the inverse canvas matrix. The snapshot made in the BlurFilter is in the
    // original surface orientation. The inverse matrix has to be applied to align the blur
    // surface with the current orientation/position of the canvas.
    SkMatrix drawInverse;
    if (canvas != nullptr && canvas->getTotalMatrix().invert(&drawInverse)) {
        matrix.postConcat(drawInverse);
    }
    return matrix;
}

BlurFilter::BlurFilter(RuntimeEffectManager& effectManager, const float maxCrossFadeRadius,
                       const float inputScale)
      : mMaxCrossFadeRadius(
                std::clamp(getDebugFloatProperty(
                                   "persist.debug.renderengine.blur_max_crossfade_radius",
                                   android::base::GetBoolProperty(
                                           "persist.debug.renderengine.blur_low_end", false)
                                           ? 0.0f
                                           : std::min(maxCrossFadeRadius, 4.0f)),
                           0.0f, maxCrossFadeRadius)),
        mVibrancySaturation(std::clamp(getDebugFloatProperty(
                                                "persist.debug.renderengine.blur_saturation",
                                                1.30f),
                                        0.0f, 3.0f)),
        mVibrancyGrain(std::clamp(getDebugFloatProperty("persist.debug.renderengine.blur_grain",
                                                        0.022f),
                                  0.0f, 0.1f)),
        mInputScale(inputScale),
        mInverseInputScale(1.0f / inputScale),
        mMixEffect(effectManager.mKnownEffects[kBlurFilter_MixEffect]) {}

float BlurFilter::getMaxCrossFadeRadius() const {
    return mMaxCrossFadeRadius;
}

SkPaint BlurFilter::setupBlurPaint(SkCanvas* canvas, const uint32_t blurRadius,
                                   const float zoomScale, const float blurAlpha,
                                   const SkRect& blurRect, sk_sp<SkImage> blurredImage,
                                   sk_sp<SkImage> input) {
    SkPaint paint;
    paint.setAlphaf(blurAlpha);

    auto blurMatrix = getShaderTransform(canvas, blurRect, mInverseInputScale, zoomScale);

    SkSamplingOptions linearSampling(SkFilterMode::kLinear, SkMipmapMode::kNone);
    const auto blurShader = blurredImage->makeShader(SkTileMode::kClamp, SkTileMode::kClamp,
                                                     linearSampling, &blurMatrix);

    const float vibrancyRamp = std::min(1.0f, static_cast<float>(blurRadius) / kVibrancyRampRadius);
    const float saturation = 1.0f + (mVibrancySaturation - 1.0f) * vibrancyRamp;
    const float grain = mVibrancyGrain * vibrancyRamp;

    if (blurRadius < mMaxCrossFadeRadius || saturation != 1.0f || grain != 0.0f) {
        SkRuntimeShaderBuilder blurBuilder(mMixEffect);
        blurBuilder.child("blurredInput") = blurShader;

        if (blurRadius < mMaxCrossFadeRadius) {
            LOG_THREAD_STATE_AND_CRASH_IF(!input);

            // For sampling Skia's API expects the inverse of what logically seems appropriate. In
            // this case you might expect the matrix to simply be the canvas matrix.
            SkMatrix inputMatrix;
            if (!canvas->getTotalMatrix().invert(&inputMatrix)) {
                ALOGE("matrix was unable to be inverted");
            }
            if (zoomScale != 1.0f) {
                inputMatrix.preTranslate(
                        blurRect.width() * (1 - zoomScale) / 2.0f,
                        blurRect.height() * (1 - zoomScale) / 2.0f);
                inputMatrix.preScale(zoomScale, zoomScale);
            }

            blurBuilder.child("originalInput") =
                    input->makeShader(SkTileMode::kClamp, SkTileMode::kClamp, linearSampling,
                                      inputMatrix);
            blurBuilder.uniform("mixFactor") = blurRadius / mMaxCrossFadeRadius;
        } else {
            blurBuilder.child("originalInput") = blurShader;
            blurBuilder.uniform("mixFactor") = 1.0f;
        }

        blurBuilder.uniform("in_saturation") = saturation;
        blurBuilder.uniform("in_grain") = grain;
        blurBuilder.uniform("in_linear") = isLinearColorSpace(*blurredImage) ? 1.0f : 0.0f;

        paint.setShader(blurBuilder.makeShader());
    } else {
        paint.setShader(blurShader);
    }

    return paint;
}

void BlurFilter::drawBlurRegion(SkCanvas* canvas, const SkRRect& effectRegion,
                                const uint32_t blurRadius, const float zoomScale,
                                const float blurAlpha, const SkRect& blurRect,
                                sk_sp<SkImage> blurredImage, sk_sp<SkImage> input) {
    SFTRACE_CALL();

    SkPaint paint =
            setupBlurPaint(canvas, blurRadius, zoomScale, blurAlpha, blurRect, blurredImage, input);

    if (effectRegion.isRect()) {
        if (blurAlpha == 1.0f) {
            paint.setBlendMode(SkBlendMode::kSrc);
        }
        canvas->drawRect(effectRegion.rect(), paint);
    } else {
        paint.setAntiAlias(true);
        canvas->drawRRect(effectRegion, paint);
    }
}

void BlurFilter::drawBlurRegion(SkCanvas* canvas, const SkPath& effectRegion,
                                const uint32_t blurRadius, const float zoomScale,
                                const float blurAlpha, const SkRect& blurRect,
                                sk_sp<SkImage> blurredImage, sk_sp<SkImage> input) {
    SFTRACE_CALL();

    SkPaint paint =
            setupBlurPaint(canvas, blurRadius, zoomScale, blurAlpha, blurRect, blurredImage, input);

    paint.setAntiAlias(true);
    canvas->drawPath(effectRegion, paint);
}

} // namespace skia
} // namespace renderengine
} // namespace android
