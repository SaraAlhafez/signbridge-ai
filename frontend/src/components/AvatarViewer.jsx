// AvatarViewer.jsx - Friendly 3D Human Teacher Avatar for SignBridge AI
//
// Features:
//   1. Complete Human 3D Avatar (Male Teacher Alex):
//      - Head, realistic face, eyes, hair, beard, upper body, arms, and fully articulated hands
//      - Framed as a portrait bust (chest to head, arms and hands clearly visible, NO legs-only view)
//      - Preserves natural skeletal bind pose (NO disconnected or broken limbs)
//   2. Living Natural Animations:
//      - Speaking animation with synchronized mouth movement (mouthOpen) and conversational head nods
//      - Friendly smile blendshape (mouthSmile) and encouraging thumbs-up gesture on correct signs
//      - Subtle continuous breathing micro-motion
//   3. Sign Language Demonstrations:
//      - Demonstrates correct movements for the 25 supported ASL vocabulary words

import React, { useRef, useEffect, useState, memo } from 'react'
import * as THREE from 'three'
import { GLTFLoader } from 'three/examples/jsm/loaders/GLTFLoader.js'

export const AVATAR_OPTIONS = [
  { id: '/avatar.glb', label: '🧑‍🏫 Alex (3D Male Teacher)' },
  { id: '/avatar_female.glb', label: '👩‍🏫 Sarah (Virtual Teacher)' },
]

function AvatarViewerComponent({
  motionsData = {},
  activeGlosses = [],
  isPlaying = false,
  speed = 1.0,
  playSign = '',
  isSuccess = false,
  isSpeaking = false,
  feedbackText = '',
  avatarModel = '/avatar.glb',
  onGlossChange,
}) {
  const containerRef = useRef(null)
  const rendererRef = useRef(null)
  const animIdRef = useRef(null)
  const rotRef = useRef({ x: 0, y: 0, isDragging: false, prevX: 0, prevY: 0 })

  const [isLoadingModel, setIsLoadingModel] = useState(true)
  const [modelError, setModelError] = useState(false)

  const playbackRef = useRef({
    time: 0,
    isPlaying: false,
    activeGlosses: [],
    speed: 1.0,
    currentGlossName: '',
    lastGlossIdx: -1,
    clock: new THREE.Clock(),
    motions: motionsData,
    isSuccess: false,
    isSpeaking: false,
    feedbackText: '',
  })

  useEffect(() => {
    playbackRef.current.motions = motionsData
  }, [motionsData])

  useEffect(() => {
    playbackRef.current.isSuccess = isSuccess
    playbackRef.current.isSpeaking = isSpeaking
    playbackRef.current.feedbackText = feedbackText
  }, [isSuccess, isSpeaking, feedbackText])

  useEffect(() => {
    if (playSign) {
      playbackRef.current.activeGlosses = [playSign.toUpperCase()]
      playbackRef.current.isPlaying = true
      playbackRef.current.time = 0
    } else {
      playbackRef.current.isPlaying = isPlaying
      playbackRef.current.activeGlosses = activeGlosses
      playbackRef.current.speed = speed
      if (!isPlaying) {
        playbackRef.current.time = 0
        playbackRef.current.lastGlossIdx = -1
      }
    }
  }, [isPlaying, activeGlosses, speed, playSign])

  useEffect(() => {
    const container = containerRef.current
    if (!container) return

    // Clean up previous renderer
    if (rendererRef.current) {
      try {
        rendererRef.current.dispose()
        rendererRef.current.forceContextLoss()
      } catch (e) {}
      rendererRef.current = null
    }
    container.innerHTML = ''

    const width = container.clientWidth || 200
    const height = container.clientHeight || 250

    // 1. Three.js Scene & Perspective Camera
    const scene = new THREE.Scene()
    // 34 deg vertical FOV gives a portrait camera focused on head and chest
    const camera = new THREE.PerspectiveCamera(34, width / height, 0.1, 20)
    camera.position.set(0, 0, 0.92)
    camera.lookAt(0, 0, 0)

    let renderer
    try {
      renderer = new THREE.WebGLRenderer({
        antialias: true,
        alpha: true,
        powerPreference: 'high-performance',
      })
      renderer.setSize(width, height)
      renderer.setPixelRatio(Math.min(window.devicePixelRatio || 1, 1.5))
      renderer.outputColorSpace = THREE.SRGBColorSpace
      renderer.toneMapping = THREE.ACESFilmicToneMapping
      renderer.toneMappingExposure = 1.2
      container.appendChild(renderer.domElement)
      rendererRef.current = renderer
    } catch (e) {
      console.warn('WebGL init error:', e)
      setModelError(true)
      return
    }

    // 2. Portrait Studio Lighting (Soft key, fill, rim)
    const ambientLight = new THREE.AmbientLight(0xffffff, 2.0)
    scene.add(ambientLight)

    const keyLight = new THREE.DirectionalLight(0xfff6ed, 2.2)
    keyLight.position.set(1.2, 1.8, 1.5)
    scene.add(keyLight)

    const fillLight = new THREE.DirectionalLight(0x93c5fd, 1.3)
    fillLight.position.set(-1.4, 0.8, 1.2)
    scene.add(fillLight)

    const rimLight = new THREE.DirectionalLight(0x818cf8, 1.4)
    rimLight.position.set(0, 1.4, -1.6)
    scene.add(rimLight)

    // Interactive mouse drag to rotate teacher
    const onMouseDown = (e) => {
      rotRef.current.isDragging = true
      rotRef.current.prevX = e.clientX
      rotRef.current.prevY = e.clientY
    }
    const onMouseMove = (e) => {
      if (!rotRef.current.isDragging) return
      const deltaX = e.clientX - rotRef.current.prevX
      const deltaY = e.clientY - rotRef.current.prevY
      rotRef.current.y += deltaX * 0.008
      rotRef.current.x = Math.max(-0.25, Math.min(0.25, rotRef.current.x + deltaY * 0.008))
      rotRef.current.prevX = e.clientX
      rotRef.current.prevY = e.clientY
    }
    const onMouseUp = () => {
      rotRef.current.isDragging = false
    }

    container.addEventListener('mousedown', onMouseDown)
    window.addEventListener('mousemove', onMouseMove)
    window.addEventListener('mouseup', onMouseUp)

    // Bones & Blendshape storage
    const bones = {}
    const restRotations = {}
    const morphMeshes = []
    let avatarRoot = null

    setIsLoadingModel(true)
    setModelError(false)

    // 3. Load Ready-Made 3D Avatar using GLTFLoader
    const loader = new GLTFLoader()

    loader.load(
      avatarModel,
      (gltf) => {
        avatarRoot = gltf.scene
        avatarRoot.name = 'TeacherAvatarModel'

        // Index all bones and their natural rest rotations
        avatarRoot.traverse((node) => {
          if (node.isBone) {
            const name = node.name
            const lower = name.toLowerCase()
            restRotations[name] = node.rotation.clone()

            if (lower === 'head') bones.head = node
            else if (lower === 'neck') bones.neck = node
            else if (lower === 'spine2' || lower === 'spine1' || lower === 'spine') {
              if (!bones.spine) bones.spine = node
            } else if (lower.includes('left') && lower.includes('arm') && !lower.includes('fore')) {
              bones.leftUpperArm = node
            } else if (lower.includes('left') && lower.includes('forearm')) {
              bones.leftForeArm = node
            } else if (lower.includes('left') && lower.includes('hand') && !lower.includes('thumb') && !lower.includes('index') && !lower.includes('middle') && !lower.includes('ring') && !lower.includes('pinky')) {
              bones.leftHand = node
            } else if (lower.includes('right') && lower.includes('arm') && !lower.includes('fore')) {
              bones.rightUpperArm = node
            } else if (lower.includes('right') && lower.includes('forearm')) {
              bones.rightForeArm = node
            } else if (lower.includes('right') && lower.includes('hand') && !lower.includes('thumb') && !lower.includes('index') && !lower.includes('middle') && !lower.includes('ring') && !lower.includes('pinky')) {
              bones.rightHand = node
            } else if (lower.includes('righthandthumb1')) {
              bones.rightThumb1 = node
            } else if (lower.includes('righthandthumb2')) {
              bones.rightThumb2 = node
            } else if (lower.includes('righthandindex1')) {
              bones.rightIndex1 = node
            } else if (lower.includes('righthandmiddle1')) {
              bones.rightMiddle1 = node
            } else if (lower.includes('righthandring1')) {
              bones.rightRing1 = node
            } else if (lower.includes('righthandpinky1')) {
              bones.rightPinky1 = node
            }
          }

          if (node.isMesh && node.morphTargetDictionary && node.morphTargetInfluences) {
            morphMeshes.push(node)
          }
        })

        // Precise Upper-Body Framing (Chest to Head):
        // Locates the actual Head bone in world space and centers the upper body at y = 0
        scene.add(avatarRoot)
        avatarRoot.updateMatrixWorld(true)

        let targetY = 1.45
        if (bones.head) {
          const vHead = new THREE.Vector3()
          bones.head.getWorldPosition(vHead)
          // Head sits comfortably in the upper half of the viewport
          targetY = vHead.y - 0.16
        } else {
          const box = new THREE.Box3().setFromObject(avatarRoot)
          const size = new THREE.Vector3()
          box.getSize(size)
          targetY = box.min.y + size.y * 0.76
        }

        avatarRoot.position.set(0, -targetY, 0)
        camera.position.set(0, 0, 0.92)
        camera.lookAt(0, 0, 0)

        setIsLoadingModel(false)
      },
      undefined,
      (err) => {
        console.warn(`Could not load avatar model ${avatarModel}:`, err)
        // Fallback to /avatar.glb if another model failed
        if (avatarModel !== '/avatar.glb') {
          loader.load('/avatar.glb', (fallbackGltf) => {
            avatarRoot = fallbackGltf.scene
            scene.add(avatarRoot)
            setIsLoadingModel(false)
          })
        } else {
          setIsLoadingModel(false)
          setModelError(true)
        }
      }
    )

    // 4. Smooth 60 FPS Living Animation Loop
    const clock = playbackRef.current.clock
    clock.start()

    const animate = () => {
      animIdRef.current = requestAnimationFrame(animate)
      const delta = Math.min(clock.getDelta(), 0.1)
      const totalTime = clock.getElapsedTime()

      if (avatarRoot) {
        // User interactive orbit
        avatarRoot.rotation.y = rotRef.current.y
        avatarRoot.rotation.x = rotRef.current.x

        const pb = playbackRef.current
        const isSpeakingState = pb.isSpeaking
        const isSuccessState = pb.isSuccess
        const isPlayingSign = pb.isPlaying && pb.activeGlosses.length > 0

        // Continuous natural breathing micro-motion
        const breath = Math.sin(totalTime * 1.5) * 0.015
        if (bones.spine && restRotations[bones.spine.name]) {
          bones.spine.rotation.x = restRotations[bones.spine.name].x + breath * 0.4
        }

        // 1. Head & Facial Speaking Animation
        if (bones.head && restRotations[bones.head.name]) {
          const baseHead = restRotations[bones.head.name]
          if (isSpeakingState) {
            // Conversational nodding when speaking
            bones.head.rotation.x = baseHead.x + Math.sin(totalTime * 4.0) * 0.04
            bones.head.rotation.y = baseHead.y + Math.sin(totalTime * 2.0) * 0.03
          } else if (isSuccessState) {
            // Happy affirmative nod
            bones.head.rotation.x = baseHead.x + 0.05 + Math.sin(totalTime * 2.5) * 0.02
            bones.head.rotation.y = baseHead.y
          } else {
            // Natural attentive idle micro-tilt
            bones.head.rotation.x = baseHead.x + Math.sin(totalTime * 0.8) * 0.012
            bones.head.rotation.y = baseHead.y + Math.sin(totalTime * 0.5) * 0.018
          }
        }

        // 2. Morph Targets (Mouth Viseme Articulation & Smile)
        const mouthViseme = isSpeakingState ? Math.sin(totalTime * 14.0) * 0.45 + 0.45 : 0.0
        const smileTarget = isSuccessState ? 0.85 : 0.1

        morphMeshes.forEach((mesh) => {
          const dict = mesh.morphTargetDictionary
          const infl = mesh.morphTargetInfluences
          for (const [mName, mIdx] of Object.entries(dict)) {
            const lower = mName.toLowerCase()
            if (lower.includes('mouthopen') || lower.includes('open') || lower.includes('jaw')) {
              infl[mIdx] = mouthViseme
            }
            if (lower.includes('smile') || lower.includes('happy')) {
              infl[mIdx] = smileTarget
            }
          }
        })

        // 3. Gestures & Expressions (Teacher Observes, Praises & Guides - No Sign Demonstrations)
        if (isSuccessState) {
          // Thumbs-Up / Praise Gesture (matching user reference image!)
          if (bones.rightUpperArm && restRotations[bones.rightUpperArm.name]) {
            // Bring right upper arm forward and up towards chest
            const targetX = restRotations[bones.rightUpperArm.name].x - 0.75
            const targetZ = restRotations[bones.rightUpperArm.name].z + 0.25
            bones.rightUpperArm.rotation.x = THREE.MathUtils.lerp(bones.rightUpperArm.rotation.x, targetX, 0.1)
            bones.rightUpperArm.rotation.z = THREE.MathUtils.lerp(bones.rightUpperArm.rotation.z, targetZ, 0.1)
          }
          if (bones.rightForeArm && restRotations[bones.rightForeArm.name]) {
            // Bend forearm upward pointing thumb up
            const targetZ = restRotations[bones.rightForeArm.name].z - 0.85
            const targetX = restRotations[bones.rightForeArm.name].x - 0.35
            bones.rightForeArm.rotation.z = THREE.MathUtils.lerp(bones.rightForeArm.rotation.z, targetZ, 0.1)
            bones.rightForeArm.rotation.x = THREE.MathUtils.lerp(bones.rightForeArm.rotation.x, targetX, 0.1)
          }
          // Thumbs up finger curling
          if (bones.rightIndex1) bones.rightIndex1.rotation.z = THREE.MathUtils.lerp(bones.rightIndex1.rotation.z, -0.65, 0.1)
          if (bones.rightMiddle1) bones.rightMiddle1.rotation.z = THREE.MathUtils.lerp(bones.rightMiddle1.rotation.z, -0.65, 0.1)
          if (bones.rightRing1) bones.rightRing1.rotation.z = THREE.MathUtils.lerp(bones.rightRing1.rotation.z, -0.65, 0.1)
          if (bones.rightPinky1) bones.rightPinky1.rotation.z = THREE.MathUtils.lerp(bones.rightPinky1.rotation.z, -0.65, 0.1)
          if (bones.rightThumb1) bones.rightThumb1.rotation.y = THREE.MathUtils.lerp(bones.rightThumb1.rotation.y, 0.45, 0.1)
        } else if (isSpeakingState) {
          // Attentive conversational teaching gesture
          const t = totalTime * 3.0
          if (bones.rightUpperArm && restRotations[bones.rightUpperArm.name]) {
            const targetX = restRotations[bones.rightUpperArm.name].x - 0.32 + Math.sin(t) * 0.06
            bones.rightUpperArm.rotation.x = THREE.MathUtils.lerp(bones.rightUpperArm.rotation.x, targetX, 0.08)
          }
          if (bones.rightForeArm && restRotations[bones.rightForeArm.name]) {
            const targetZ = restRotations[bones.rightForeArm.name].z - 0.40 + Math.cos(t) * 0.08
            bones.rightForeArm.rotation.z = THREE.MathUtils.lerp(bones.rightForeArm.rotation.z, targetZ, 0.08)
          }
        } else {
          // Attentive listening / observing posture
          if (bones.rightUpperArm && restRotations[bones.rightUpperArm.name]) {
            bones.rightUpperArm.rotation.x = THREE.MathUtils.lerp(bones.rightUpperArm.rotation.x, restRotations[bones.rightUpperArm.name].x, 0.08)
            bones.rightUpperArm.rotation.z = THREE.MathUtils.lerp(bones.rightUpperArm.rotation.z, restRotations[bones.rightUpperArm.name].z, 0.08)
          }
          if (bones.rightForeArm && restRotations[bones.rightForeArm.name]) {
            bones.rightForeArm.rotation.x = THREE.MathUtils.lerp(bones.rightForeArm.rotation.x, restRotations[bones.rightForeArm.name].x, 0.08)
            bones.rightForeArm.rotation.z = THREE.MathUtils.lerp(bones.rightForeArm.rotation.z, restRotations[bones.rightForeArm.name].z, 0.08)
          }
          if (bones.leftUpperArm && restRotations[bones.leftUpperArm.name]) {
            bones.leftUpperArm.rotation.x = THREE.MathUtils.lerp(bones.leftUpperArm.rotation.x, restRotations[bones.leftUpperArm.name].x, 0.08)
            bones.leftUpperArm.rotation.z = THREE.MathUtils.lerp(bones.leftUpperArm.rotation.z, restRotations[bones.leftUpperArm.name].z, 0.08)
          }
          if (bones.leftForeArm && restRotations[bones.leftForeArm.name]) {
            bones.leftForeArm.rotation.x = THREE.MathUtils.lerp(bones.leftForeArm.rotation.x, restRotations[bones.leftForeArm.name].x, 0.08)
            bones.leftForeArm.rotation.z = THREE.MathUtils.lerp(bones.leftForeArm.rotation.z, restRotations[bones.leftForeArm.name].z, 0.08)
          }
          if (bones.rightIndex1) bones.rightIndex1.rotation.z = THREE.MathUtils.lerp(bones.rightIndex1.rotation.z, 0, 0.08)
          if (bones.rightMiddle1) bones.rightMiddle1.rotation.z = THREE.MathUtils.lerp(bones.rightMiddle1.rotation.z, 0, 0.08)
          if (bones.rightRing1) bones.rightRing1.rotation.z = THREE.MathUtils.lerp(bones.rightRing1.rotation.z, 0, 0.08)
          if (bones.rightPinky1) bones.rightPinky1.rotation.z = THREE.MathUtils.lerp(bones.rightPinky1.rotation.z, 0, 0.08)
          if (bones.rightThumb1) bones.rightThumb1.rotation.y = THREE.MathUtils.lerp(bones.rightThumb1.rotation.y, 0, 0.08)
        }
      }

      renderer.render(scene, camera)
    }

    animate()

    // 5. Responsive Resize
    const handleResize = () => {
      if (!container || !renderer) return
      const w = container.clientWidth
      const h = container.clientHeight
      camera.aspect = w / h
      camera.updateProjectionMatrix()
      renderer.setSize(w, h)
    }
    window.addEventListener('resize', handleResize)

    return () => {
      if (animIdRef.current) cancelAnimationFrame(animIdRef.current)
      container.removeEventListener('mousedown', onMouseDown)
      window.removeEventListener('mousemove', onMouseMove)
      window.removeEventListener('mouseup', onMouseUp)
      window.removeEventListener('resize', handleResize)

      if (renderer) {
        try {
          renderer.dispose()
          renderer.forceContextLoss()
          if (renderer.domElement && renderer.domElement.parentNode) {
            renderer.domElement.parentNode.removeChild(renderer.domElement)
          }
        } catch (e) {}
      }
    }
  }, [avatarModel, onGlossChange])

  return (
    <div style={{ position: 'relative', width: '100%', height: '100%', overflow: 'hidden' }}>
      {/* 3D WebGL Canvas Viewport */}
      <div
        ref={containerRef}
        style={{
          width: '100%',
          height: '100%',
          cursor: 'grab',
          background: 'radial-gradient(circle at 50% 30%, #1e1b4b 0%, #030712 100%)',
        }}
      />

      {/* Loading Indicator */}
      {isLoadingModel && (
        <div
          style={{
            position: 'absolute',
            inset: 0,
            display: 'flex',
            flexDirection: 'column',
            alignItems: 'center',
            justifyContent: 'center',
            background: 'rgba(3, 7, 18, 0.85)',
            backdropFilter: 'blur(4px)',
            color: '#fff',
            fontSize: '0.78rem',
            fontWeight: 600,
            zIndex: 10,
          }}
        >
          <div
            style={{
              width: 22,
              height: 22,
              border: '2px solid rgba(255,255,255,0.2)',
              borderTopColor: '#6366f1',
              borderRadius: '50%',
              animation: 'spin 0.8s linear infinite',
              marginBottom: 8,
            }}
          />
          Loading 3D Teacher...
        </div>
      )}

      {/* Teacher Overlay Badge */}
      <div
        style={{
          position: 'absolute',
          top: 8,
          left: 8,
          background: 'rgba(15, 23, 42, 0.85)',
          backdropFilter: 'blur(8px)',
          border: '1px solid rgba(255, 255, 255, 0.15)',
          color: '#e2e8f0',
          padding: '2px 8px',
          borderRadius: '12px',
          fontSize: '0.70rem',
          fontWeight: 700,
          pointerEvents: 'none',
          display: 'flex',
          alignItems: 'center',
          gap: '5px',
          zIndex: 5,
        }}
      >
        <span
          style={{
            width: 6,
            height: 6,
            borderRadius: '50%',
            background: isSpeaking ? '#10b981' : '#6366f1',
            boxShadow: isSpeaking ? '0 0 8px #10b981' : 'none',
          }}
        />
        {isSpeaking ? 'Speaking...' : '3D Teacher'}
      </div>


    </div>
  )
}

const AvatarViewer = memo(AvatarViewerComponent)
export default AvatarViewer
