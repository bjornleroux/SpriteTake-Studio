using System;
using System.Collections.Generic;
using UnityEngine;

namespace SpriteStudio.Character
{
    public enum ParameterKind { Float, Int, Bool, Trigger }

    [Serializable]
    public struct ParameterDefinition
    {
        public string name;
        public ParameterKind kind;
    }

    [Serializable]
    public struct StateDefinition
    {
        public string name;
        public string kind; // loop, one_shot, hold
        public string[] clips;
        public Vector2 speedRange; // zero when not a gait
    }

    /// <summary>An imported character: units, facing policy, controller parameters and every clip.</summary>
    public class CharacterDefinition : ScriptableObject
    {
        public string characterId;
        public string templateId;
        public string templateHash;
        public string gateStatus; // validated or draft
        public float pixelsPerUnit;
        public float fps = 24;
        public bool authoredFacingRight = true;
        public bool mirror = true;
        public bool swapAnatomy = true;
        public string defaultState;
        public List<ParameterDefinition> parameters = new();
        public List<StateDefinition> states = new();
        public List<ClipData> clips = new();
        public RuntimeAnimatorController controller;
        [Tooltip("The .sscharacter this was imported from; replacing it re-imports.")]
        public string sourceIndex;

        public ClipData Clip(string clipName) => clips.Find(c => c != null && c.clipName == clipName);
    }
}
