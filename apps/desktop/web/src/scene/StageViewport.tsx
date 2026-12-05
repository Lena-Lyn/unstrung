import React, { useEffect, useImperativeHandle, useRef, useState } from 'react';
import type { ActionEvent, ConductorTelemetry } from '../types/protocol';
import { GrandPianoStage } from './GrandPianoStage';
import { UnifiedInstrumentStage } from './UnifiedInstrumentStage';
import type {
  BackdropPreset,
  CameraPreset,
  DirectNoteHandler,
  ExternalModelResult,
  MouseBatonHandler,
  PhaseWheelHandler,
  StageController,
  StageInstrumentContext,
  StageViewMode,
  TriggerChordPadHandler,
} from './StageTypes';

export interface StageViewportHandle {
  handleActionEvent: (event: ActionEvent) => void;
  updateTelemetry: (telemetry: ConductorTelemetry) => void;
  setAnalogPressure: (pressure: number, bend?: number) => void;
  getElement: () => HTMLDivElement | null;
  loadExternalModel: (file: File) => Promise<ExternalModelResult>;
  resetBuiltInModel: () => void;
}

interface StageViewportProps {
  viewMode: StageViewMode;
  backdropPreset: BackdropPreset;
  cameraPreset: CameraPreset;
  showEnergyRibbons: boolean;
  instrumentContext: StageInstrumentContext;
  onDirectNote: DirectNoteHandler;
  onTriggerChordPad: TriggerChordPadHandler;
  onPhaseWheel: PhaseWheelHandler;
  onMouseBaton: MouseBatonHandler;
  onModelDropFeedback?: (result: ExternalModelResult) => void;
}

export const StageViewport = React.forwardRef<StageViewportHandle, StageViewportProps>(
  (
    {
      viewMode,
      backdropPreset,
      cameraPreset,
      showEnergyRibbons,
      instrumentContext,
      onDirectNote,
      onTriggerChordPad,
      onPhaseWheel,
      onMouseBaton,
      onModelDropFeedback,
    },
    ref,
  ) => {
    const containerRef = useRef<HTMLDivElement | null>(null);
    const stageRef = useRef<StageController | null>(null);
    const pianoRef = useRef<GrandPianoStage | null>(null);
    const [dragOver, setDragOver] = useState(false);

    const directNoteRef = useRef(onDirectNote);
    directNoteRef.current = onDirectNote;
    const triggerChordPadRef = useRef(onTriggerChordPad);
    triggerChordPadRef.current = onTriggerChordPad;
    const phaseWheelRef = useRef(onPhaseWheel);
    phaseWheelRef.current = onPhaseWheel;
    const mouseBatonRef = useRef(onMouseBaton);
    mouseBatonRef.current = onMouseBaton;
    const contextRef = useRef(instrumentContext);
    contextRef.current = instrumentContext;

    useImperativeHandle(
      ref,
      () => ({
        handleActionEvent: (event: ActionEvent) => {
          stageRef.current?.handleActionEvent(event);
        },
        updateTelemetry: (telemetry: ConductorTelemetry) => {
          stageRef.current?.updateTelemetry(telemetry);
        },
        setAnalogPressure: (pressure: number, bend = 0) => {
          stageRef.current?.setAnalogPressure?.(pressure, bend);
        },
        getElement: () => containerRef.current,
        loadExternalModel: async (file: File) => {
          if (!pianoRef.current) {
            return { loaded: false, boundKeys: 0, message: 'Grand Piano view is inactive' };
          }
          return pianoRef.current.loadExternalModel(file);
        },
        resetBuiltInModel: () => {
          pianoRef.current?.resetToBuiltInModel();
        },
      }),
      [],
    );

    useEffect(() => {
      const el = containerRef.current;
      if (!el) return;

      let controller: StageController;
      if (viewMode === 'piano') {
        const piano = new GrandPianoStage(el, {
          onDirectNote: (midi, vel, down) => directNoteRef.current(midi, vel, down),
          onMouseBaton: (dx, dy, xn, yn, wd, ld, rd) =>
            mouseBatonRef.current(dx, dy, xn, yn, wd, ld, rd),
        });
        piano.setShowEnergyRibbons(showEnergyRibbons);
        pianoRef.current = piano;
        controller = piano;
      } else {
        pianoRef.current = null;
        const alien = new UnifiedInstrumentStage(el, {
          onDirectNote: (midi, vel, down) => directNoteRef.current(midi, vel, down),
          onTriggerChordPad: (rootRelPc, quality, vel, down) =>
            triggerChordPadRef.current(rootRelPc, quality, vel, down),
          onPhaseWheel: (delta, vel) => phaseWheelRef.current(delta, vel),
          onMouseBaton: (dx, dy, xn, yn, wd, ld, rd) =>
            mouseBatonRef.current(dx, dy, xn, yn, wd, ld, rd),
        });
        alien.setShowEnergyRibbons(showEnergyRibbons);
        alien.setInstrumentContext(contextRef.current);
        controller = alien;
      }

      controller.setBackdropPreset(backdropPreset);
      controller.setCameraPreset(cameraPreset);
      stageRef.current = controller;

      const observer = new ResizeObserver((entries) => {
        for (const entry of entries) {
          controller.resize(entry.contentRect.width, entry.contentRect.height);
        }
      });
      observer.observe(el);

      return () => {
        observer.disconnect();
        stageRef.current = null;
        pianoRef.current = null;
        controller.dispose();
      };
    }, [viewMode]);

    useEffect(() => {
      stageRef.current?.setBackdropPreset(backdropPreset);
    }, [backdropPreset]);

    useEffect(() => {
      stageRef.current?.setCameraPreset(cameraPreset);
    }, [cameraPreset]);

    useEffect(() => {
      stageRef.current?.setShowEnergyRibbons?.(showEnergyRibbons);
    }, [showEnergyRibbons]);

    useEffect(() => {
      stageRef.current?.setInstrumentContext?.(instrumentContext);
    }, [instrumentContext]);

    const handleDrop = async (e: React.DragEvent<HTMLDivElement>) => {
      e.preventDefault();
      setDragOver(false);
      const file = e.dataTransfer.files?.[0];
      if (!file) return;
      const lower = file.name.toLowerCase();
      if (!lower.endsWith('.glb') && !lower.endsWith('.gltf')) return;
      if (pianoRef.current) {
        const res = await pianoRef.current.loadExternalModel(file);
        onModelDropFeedback?.(res);
      }
    };

    return (
      <div
        ref={containerRef}
        className={`stage-viewport ${dragOver ? 'stage-viewport--drag' : ''} ${
          backdropPreset === 'transparent' ? 'stage-viewport--transparent' : ''
        }`}
        onDragOver={(e) => {
          if (viewMode === 'piano') {
            e.preventDefault();
            setDragOver(true);
          }
        }}
        onDragLeave={() => setDragOver(false)}
        onDrop={handleDrop}
      />
    );
  },
);
StageViewport.displayName = 'StageViewport';
