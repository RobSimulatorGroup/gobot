/*
 * Gobot standalone control SDK public visibility macros.
 * Copyright (c) 2021-2026, RobSimulatorGroup.
 * SPDX-License-Identifier: Apache-2.0
 */

#ifndef GOBOT_CONTROL_EXPORT_H
#define GOBOT_CONTROL_EXPORT_H

#if defined(GOBOT_CONTROL_SHARED)
#if defined(_WIN32) || defined(__CYGWIN__)
#if defined(GOBOT_CONTROL_BUILDING)
#define GOBOT_CONTROL_API __declspec(dllexport)
#else
#define GOBOT_CONTROL_API __declspec(dllimport)
#endif
#elif defined(__GNUC__) || defined(__clang__)
#define GOBOT_CONTROL_API __attribute__((visibility("default")))
#else
#define GOBOT_CONTROL_API
#endif
#else
#define GOBOT_CONTROL_API
#endif

#endif /* GOBOT_CONTROL_EXPORT_H */
