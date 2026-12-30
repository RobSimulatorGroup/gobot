// The gobot is a robot simulation platform.
// Copyright(c) 2021-2026, RobSimulatorGroup, Qiqi Wu<1258552199@qq.com>.
// SPDX-License-Identifier: Apache-2.0

/**
 * Non-React visualization state store.
 * Decouples frame ingestion (3D render loop) from throttled React UI subscriptions.
 */

import type { VizFrame, VizScene } from "../protocol/types.ts";

export interface VizStoreSnapshot {
  readonly scene: VizScene | null;
  readonly activeFrame: VizFrame | null;
  readonly frameIndex: number;
  readonly frameCount: number;
  readonly uiNotificationCount: number;
}

export class VizStore {
  private scene: VizScene | null = null;
  private frames: readonly VizFrame[] = [];
  private frameIndex = 0;
  private activeFrame: VizFrame | null = null;
  private uiNotificationCount = 0;
  private lastUiNotifyMs = 0;
  private pendingTimer: ReturnType<typeof setTimeout> | null = null;
  private readonly minUiIntervalMs: number;
  private readonly listeners = new Set<() => void>();
  private cachedSnapshot: VizStoreSnapshot;

  constructor(minUiIntervalMs = 80) {
    this.minUiIntervalMs = minUiIntervalMs;
    this.cachedSnapshot = this.buildSnapshot();
  }

  private buildSnapshot(): VizStoreSnapshot {
    return {
      scene: this.scene,
      activeFrame: this.activeFrame,
      frameIndex: this.frameIndex,
      frameCount: this.frames.length,
      uiNotificationCount: this.uiNotificationCount,
    };
  }

  public subscribe = (listener: () => void): (() => void) => {
    this.listeners.add(listener);
    return () => {
      this.listeners.delete(listener);
    };
  };

  public getSnapshot = (): VizStoreSnapshot => this.cachedSnapshot;

  public setSample(scene: VizScene, frames: readonly VizFrame[]): void {
    this.scene = scene;
    this.frames = frames;
    this.frameIndex = 0;
    this.activeFrame = frames[0] ?? null;
    this.notifyNow();
  }

  public setFrameIndex(index: number, immediate = true): VizFrame | null {
    if (this.frames.length === 0) return null;
    const clamped = Math.max(0, Math.min(index, this.frames.length - 1));
    this.frameIndex = clamped;
    this.activeFrame = this.frames[clamped];
    if (immediate) {
      this.notifyNow();
    } else {
      this.notifyThrottled();
    }
    return this.activeFrame;
  }

  public pushLiveFrame(frame: VizFrame): void {
    this.activeFrame = frame;
    const isDiscrete =
      frame.paused ||
      frame.faulted ||
      frame.delivery_kind === "snapshot" ||
      frame.delivery_kind === "command_result" ||
      frame.delivery_kind === "state_change";
    if (isDiscrete) {
      this.notifyNow();
    } else {
      this.notifyThrottled();
    }
  }

  private notifyNow(): void {
    if (this.pendingTimer !== null) {
      clearTimeout(this.pendingTimer);
      this.pendingTimer = null;
    }
    this.lastUiNotifyMs = Date.now();
    this.uiNotificationCount += 1;
    this.cachedSnapshot = this.buildSnapshot();
    for (const listener of this.listeners) {
      listener();
    }
  }

  private notifyThrottled(): void {
    const now = Date.now();
    const elapsed = now - this.lastUiNotifyMs;
    if (elapsed >= this.minUiIntervalMs) {
      this.notifyNow();
      return;
    }
    if (this.pendingTimer === null) {
      this.pendingTimer = setTimeout(() => {
        this.pendingTimer = null;
        this.notifyNow();
      }, this.minUiIntervalMs - elapsed);
    }
  }

  public dispose(): void {
    if (this.pendingTimer !== null) {
      clearTimeout(this.pendingTimer);
      this.pendingTimer = null;
    }
    this.listeners.clear();
  }
}
