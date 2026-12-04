"""Le Mans Ultimate adapter, using the game's built-in shared memory ("LMU_Data").

The layout mirrors the SDK headers LMU ships in
`<LMU install>/Support/SharedMemoryInterface/` (InternalsPlugin.hpp and
SharedMemoryInterface.hpp, packed with #pragma pack(4)). Those headers can't be
redistributed, so the structs below are a hand-written ctypes description of
the same layout. If a game update changes the header, re-check the field order
here; `python -m engineer --sim lmu --diagnose` prints sanity checks.

In game: Settings > Gameplay > "Enable Plugins" may need to be ON for the
shared memory to be published.
"""
from __future__ import annotations

import ctypes as C
import ctypes.wintypes as W
import mmap
import sys

from ..model import Car, Flag, SessionType, Snapshot, Wheel
from ..spotter import classify, unit
from .base import SimSource

MAP_NAME = "LMU_Data"
MAX_PATH = 260
MAX_VEH = 104


class _S(C.Structure):
    """Structs from InternalsPlugin.hpp, which is wrapped in #pragma pack(4)."""
    _layout_ = "ms"
    _pack_ = 4


class _S8(C.Structure):
    """Structs from SharedMemoryInterface.hpp. They're declared *after* InternalsPlugin.hpp pops its
    pack(4), so they use MSVC's default 8-byte packing: e.g. 4 bytes of padding before the size_t
    scoringStreamSize."""
    _layout_ = "ms"


class Vec3(_S):
    _fields_ = [("x", C.c_double), ("y", C.c_double), ("z", C.c_double)]


class TelemWheel(_S):
    _fields_ = [
        ("mSuspensionDeflection", C.c_double), ("mRideHeight", C.c_double), ("mSuspForce", C.c_double),
        ("mBrakeTemp", C.c_double), ("mBrakePressure", C.c_double), ("mRotation", C.c_double),
        ("mLateralPatchVel", C.c_double), ("mLongitudinalPatchVel", C.c_double),
        ("mLateralGroundVel", C.c_double), ("mLongitudinalGroundVel", C.c_double),
        ("mCamber", C.c_double), ("mLateralForce", C.c_double), ("mLongitudinalForce", C.c_double),
        ("mTireLoad", C.c_double), ("mGripFract", C.c_double), ("mPressure", C.c_double),
        ("mTemperature", C.c_double * 3), ("mWear", C.c_double), ("mTerrainName", C.c_char * 16),
        ("mSurfaceType", C.c_ubyte), ("mFlat", C.c_bool), ("mDetached", C.c_bool),
        ("mStaticUndeflectedRadius", C.c_ubyte), ("mVerticalTireDeflection", C.c_double),
        ("mWheelYLocation", C.c_double), ("mToe", C.c_double), ("mTireCarcassTemperature", C.c_double),
        ("mTireInnerLayerTemperature", C.c_double * 3), ("mOptimalTemp", C.c_float),
        ("mCompoundIndex", C.c_ubyte), ("mCompoundType", C.c_ubyte), ("mExpansion", C.c_ubyte * 18),
    ]


class TelemInfo(_S):
    _fields_ = [
        ("mID", C.c_int32), ("mDeltaTime", C.c_double), ("mElapsedTime", C.c_double),
        ("mLapNumber", C.c_int32), ("mLapStartET", C.c_double),
        ("mVehicleName", C.c_char * 64), ("mTrackName", C.c_char * 64),
        ("mPos", Vec3), ("mLocalVel", Vec3), ("mLocalAccel", Vec3),
        ("mOri", Vec3 * 3), ("mLocalRot", Vec3), ("mLocalRotAccel", Vec3),
        ("mGear", C.c_int32), ("mEngineRPM", C.c_double), ("mEngineWaterTemp", C.c_double),
        ("mEngineOilTemp", C.c_double), ("mClutchRPM", C.c_double),
        ("mUnfilteredThrottle", C.c_double), ("mUnfilteredBrake", C.c_double),
        ("mUnfilteredSteering", C.c_double), ("mUnfilteredClutch", C.c_double),
        ("mFilteredThrottle", C.c_double), ("mFilteredBrake", C.c_double),
        ("mFilteredSteering", C.c_double), ("mFilteredClutch", C.c_double),
        ("mSteeringShaftTorque", C.c_double), ("mFront3rdDeflection", C.c_double),
        ("mRear3rdDeflection", C.c_double), ("mFrontWingHeight", C.c_double),
        ("mFrontRideHeight", C.c_double), ("mRearRideHeight", C.c_double), ("mDrag", C.c_double),
        ("mFrontDownforce", C.c_double), ("mRearDownforce", C.c_double),
        ("mFuel", C.c_double), ("mEngineMaxRPM", C.c_double), ("mScheduledStops", C.c_ubyte),
        ("mOverheating", C.c_bool), ("mDetached", C.c_bool), ("mHeadlights", C.c_bool),
        ("mDentSeverity", C.c_ubyte * 8), ("mLastImpactET", C.c_double),
        ("mLastImpactMagnitude", C.c_double), ("mLastImpactPos", Vec3),
        ("mEngineTorque", C.c_double), ("mCurrentSector", C.c_int32), ("mSpeedLimiter", C.c_ubyte),
        ("mMaxGears", C.c_ubyte), ("mFrontTireCompoundIndex", C.c_ubyte),
        ("mRearTireCompoundIndex", C.c_ubyte), ("mFuelCapacity", C.c_double),
        ("mFrontFlapActivated", C.c_ubyte), ("mRearFlapActivated", C.c_ubyte),
        ("mRearFlapLegalStatus", C.c_ubyte), ("mIgnitionStarter", C.c_ubyte),
        ("mFrontTireCompoundName", C.c_char * 18), ("mRearTireCompoundName", C.c_char * 18),
        ("mSpeedLimiterAvailable", C.c_ubyte), ("mAntiStallActivated", C.c_ubyte),
        ("mUnused", C.c_ubyte * 2), ("mVisualSteeringWheelRange", C.c_float),
        ("mRearBrakeBias", C.c_double), ("mTurboBoostPressure", C.c_double),
        ("mPhysicsToGraphicsOffset", C.c_float * 3), ("mPhysicalSteeringWheelRange", C.c_float),
        ("mDeltaBest", C.c_double), ("mBatteryChargeFraction", C.c_double),
        ("mElectricBoostMotorTorque", C.c_double), ("mElectricBoostMotorRPM", C.c_double),
        ("mElectricBoostMotorTemperature", C.c_double), ("mElectricBoostWaterTemperature", C.c_double),
        ("mElectricBoostMotorState", C.c_ubyte), ("mLapInvalidated", C.c_bool),
        ("mABSActive", C.c_bool), ("mTCActive", C.c_bool), ("mSpeedLimiterActive", C.c_bool),
        ("mWiperState", C.c_uint8), ("mTC", C.c_uint8), ("mTCMax", C.c_uint8),
        ("mTCSlip", C.c_uint8), ("mTCSlipMax", C.c_uint8), ("mTCCut", C.c_uint8),
        ("mTCCutMax", C.c_uint8), ("mABS", C.c_uint8), ("mABSMax", C.c_uint8),
        ("mMotorMap", C.c_uint8), ("mMotorMapMax", C.c_uint8), ("mMigration", C.c_uint8),
        ("mMigrationMax", C.c_uint8), ("mFrontAntiSway", C.c_uint8), ("mFrontAntiSwayMax", C.c_uint8),
        ("mRearAntiSway", C.c_uint8), ("mRearAntiSwayMax", C.c_uint8),
        ("mLiftAndCoastProgress", C.c_uint8), ("mTrackLimitsSteps", C.c_uint8),
        ("mRegen", C.c_float), ("mSoC", C.c_float), ("mVirtualEnergy", C.c_float),
        ("mTimeGapCarAhead", C.c_float), ("mTimeGapCarBehind", C.c_float),
        ("mTimeGapPlaceAhead", C.c_float), ("mTimeGapPlaceBehind", C.c_float),
        ("mVehicleModel", C.c_char * 30), ("mVehicleClass", C.c_uint8),
        ("mVehicleChampionship", C.c_uint8), ("mExpansion", C.c_ubyte * 20),
        ("mWheel", TelemWheel * 4),
    ]


class VehScoring(_S):
    _fields_ = [
        ("mID", C.c_int32), ("mDriverName", C.c_char * 32), ("mVehicleName", C.c_char * 64),
        ("mTotalLaps", C.c_int16), ("mSector", C.c_int8), ("mFinishStatus", C.c_int8),
        ("mLapDist", C.c_double), ("mPathLateral", C.c_double), ("mTrackEdge", C.c_double),
        ("mBestSector1", C.c_double), ("mBestSector2", C.c_double), ("mBestLapTime", C.c_double),
        ("mLastSector1", C.c_double), ("mLastSector2", C.c_double), ("mLastLapTime", C.c_double),
        ("mCurSector1", C.c_double), ("mCurSector2", C.c_double),
        ("mNumPitstops", C.c_int16), ("mNumPenalties", C.c_int16), ("mIsPlayer", C.c_bool),
        ("mControl", C.c_int8), ("mInPits", C.c_bool), ("mPlace", C.c_ubyte),
        ("mVehicleClass", C.c_char * 32),
        ("mTimeBehindNext", C.c_double), ("mLapsBehindNext", C.c_int32),
        ("mTimeBehindLeader", C.c_double), ("mLapsBehindLeader", C.c_int32), ("mLapStartET", C.c_double),
        ("mPos", Vec3), ("mLocalVel", Vec3), ("mLocalAccel", Vec3), ("mOri", Vec3 * 3),
        ("mLocalRot", Vec3), ("mLocalRotAccel", Vec3),
        ("mHeadlights", C.c_ubyte), ("mPitState", C.c_ubyte), ("mServerScored", C.c_ubyte),
        ("mIndividualPhase", C.c_ubyte), ("mQualification", C.c_int32),
        ("mTimeIntoLap", C.c_double), ("mEstimatedLapTime", C.c_double),
        ("mPitGroup", C.c_char * 24), ("mFlag", C.c_ubyte), ("mUnderYellow", C.c_bool),
        ("mCountLapFlag", C.c_ubyte), ("mInGarageStall", C.c_bool), ("mUpgradePack", C.c_ubyte * 16),
        ("mPitLapDist", C.c_float), ("mBestLapSector1", C.c_float), ("mBestLapSector2", C.c_float),
        ("mSteamID", C.c_uint64), ("mVehFilename", C.c_char * 32), ("mAttackMode", C.c_int16),
        ("mFuelFraction", C.c_ubyte), ("mDRSState", C.c_bool), ("mExpansion", C.c_ubyte * 4),
    ]


class ScoringInfo(_S):
    _fields_ = [
        ("mTrackName", C.c_char * 64), ("mSession", C.c_int32), ("mCurrentET", C.c_double),
        ("mEndET", C.c_double), ("mMaxLaps", C.c_int32), ("mLapDist", C.c_double),
        ("mResultsStream", C.c_void_p), ("mNumVehicles", C.c_int32), ("mGamePhase", C.c_ubyte),
        ("mYellowFlagState", C.c_int8), ("mSectorFlag", C.c_int8 * 3), ("mStartLight", C.c_ubyte),
        ("mNumRedLights", C.c_ubyte), ("mInRealtime", C.c_bool), ("mPlayerName", C.c_char * 32),
        ("mPlrFileName", C.c_char * 64), ("mDarkCloud", C.c_double), ("mRaining", C.c_double),
        ("mAmbientTemp", C.c_double), ("mTrackTemp", C.c_double), ("mWind", Vec3),
        ("mMinPathWetness", C.c_double), ("mMaxPathWetness", C.c_double),
        ("mGameMode", C.c_ubyte), ("mIsPasswordProtected", C.c_bool), ("mServerPort", C.c_uint16),
        ("mServerPublicIP", C.c_uint32), ("mMaxPlayers", C.c_int32), ("mServerName", C.c_char * 32),
        ("mStartET", C.c_float), ("mAvgPathWetness", C.c_double), ("mSessionTimeRemaining", C.c_float),
        ("mTimeOfDay", C.c_float), ("mIsFixedSetup", C.c_bool), ("mTrackGripLevel", C.c_uint8),
        ("mCloudCoverage", C.c_uint8), ("mTrackLimitsStepsPerPenalty", C.c_uint8),
        ("mTrackLimitsStepsPerPoint", C.c_uint8), ("mExpansion", C.c_ubyte * 187),
        ("mVehicle", C.c_void_p),
    ]


class AppState(_S):
    _fields_ = [
        ("mAppWindow", C.c_void_p), ("mWidth", C.c_uint32), ("mHeight", C.c_uint32),
        ("mRefreshRate", C.c_uint32), ("mWindowed", C.c_uint32), ("mOptionsLocation", C.c_ubyte),
        ("mOptionsPage", C.c_char * 31), ("mExpansion", C.c_ubyte * 204),
    ]


class Generic(_S8):
    _fields_ = [("events", C.c_uint32 * 16), ("gameVersion", C.c_int32), ("FFBTorque", C.c_float),
                ("appInfo", AppState)]


class Paths(_S8):
    _fields_ = [(n, C.c_char * MAX_PATH) for n in
                ("userData", "customVariables", "stewardResults", "playerProfile", "pluginsFolder")]


class ScoringData(_S8):
    _fields_ = [("scoringInfo", ScoringInfo), ("scoringStreamSize", C.c_size_t),
                ("vehScoringInfo", VehScoring * MAX_VEH), ("scoringStream", C.c_char * 65536)]


class TelemetryData(_S8):
    _fields_ = [("activeVehicles", C.c_uint8), ("playerVehicleIdx", C.c_uint8),
                ("playerHasVehicle", C.c_bool), ("telemInfo", TelemInfo * MAX_VEH)]


class Layout(_S8):
    _fields_ = [("generic", Generic), ("paths", Paths), ("scoring", ScoringData), ("telemetry", TelemetryData)]


def _s(b: bytes) -> str:
    return b.split(b"\0", 1)[0].decode("utf-8", "replace").strip()


_VEH_CLASS = {0: "Hypercar", 2: "LMP2", 3: "LMP2", 4: "LMP3", 5: "GTE", 6: "GT3"}
# Rough class speed order so we can warn about faster classes approaching.
_CLASS_RANK = {"hypercar": 0, "lmh": 0, "lmdh": 0, "lmp2": 1, "lmp3": 2, "gte": 3, "lmgte": 3, "gt3": 4, "lmgt3": 4}


def class_rank(name: str) -> int:
    n = name.lower().replace(" ", "").replace("_", "")
    for key, rank in _CLASS_RANK.items():
        if key in n:
            return rank
    return 9


def _k_to_c(k: float) -> float | None:
    return k - 273.15 if k > 1.0 else None


class LMUSource(SimSource):
    name = "lmu"

    def __init__(self):
        self._mm: mmap.mmap | None = None
        self._last_et = None

    # -- connection -------------------------------------------------------
    def _mapping_exists(self) -> bool:
        if sys.platform != "win32":
            return False
        k32 = C.WinDLL("kernel32", use_last_error=True)
        k32.OpenFileMappingW.restype = W.HANDLE
        h = k32.OpenFileMappingW(0x0004, False, MAP_NAME)  # FILE_MAP_READ
        if h:
            k32.CloseHandle(h)
            return True
        return False

    def connect(self) -> bool:
        if self._mm is not None:
            return True
        # mmap.mmap(-1, ..., tagname) would silently *create* an empty mapping if
        # the game isn't running, so check that it exists first.
        if not self._mapping_exists():
            return False
        self._mm = mmap.mmap(-1, C.sizeof(Layout), tagname=MAP_NAME, access=mmap.ACCESS_READ)
        return True

    def close(self) -> None:
        if self._mm is not None:
            self._mm.close()
            self._mm = None

    def _copy(self) -> Layout:
        # Copy the whole block in one go. LMU offers a cooperative spin lock, but
        # a full memcpy is a few hundred KB and takes microseconds; the sanity
        # checks in read() discard the rare torn frame.
        return Layout.from_buffer_copy(self._mm[: C.sizeof(Layout)])

    # -- read ------------------------------------------------------------
    def read(self) -> Snapshot | None:
        if not self.connect():
            return None
        d = self._copy()
        sc = d.scoring.scoringInfo
        tel = d.telemetry
        if not tel.playerHasVehicle or tel.activeVehicles == 0:
            return None
        n = max(0, min(sc.mNumVehicles, MAX_VEH))
        p = tel.telemInfo[min(tel.playerVehicleIdx, MAX_VEH - 1)]
        veh = [d.scoring.vehScoringInfo[i] for i in range(n)]
        me = next((v for v in veh if v.mIsPlayer), None) or next((v for v in veh if v.mID == p.mID), None)
        if me is None:
            return None

        session = SessionType.UNKNOWN
        if 1 <= sc.mSession <= 4 or sc.mSession in (0, 9):
            session = SessionType.PRACTICE
        elif 5 <= sc.mSession <= 8:
            session = SessionType.QUALIFYING
        elif 10 <= sc.mSession <= 13:
            session = SessionType.RACE

        flag = Flag.GREEN
        if sc.mGamePhase == 6:
            flag = Flag.FCY
        elif sc.mGamePhase == 7:
            flag = Flag.RED
        elif sc.mGamePhase == 8 or me.mFinishStatus == 1:
            flag = Flag.CHEQUERED
        yellow_sectors = tuple(bool(x == 1) for x in sc.mSectorFlag)
        if flag == Flag.GREEN and any(yellow_sectors):
            flag = Flag.YELLOW

        track_len = sc.mLapDist if sc.mLapDist > 0 else None
        my_class = _s(me.mVehicleClass) or _VEH_CLASS.get(p.mVehicleClass, "")

        # Cars: build list and find who is directly ahead/behind on the road.
        cars: list[Car] = []
        for v in veh:
            pct = (v.mLapDist / track_len) if track_len else None
            cars.append(Car(
                idx=v.mID, name=_s(v.mDriverName), car_class=_s(v.mVehicleClass), position=v.mPlace,
                lap=v.mTotalLaps + 1, lap_pct=pct,
                last_lap=v.mLastLapTime if v.mLastLapTime > 0 else None,
                best_lap=v.mBestLapTime if v.mBestLapTime > 0 else None,
                in_pit=bool(v.mInPits), is_player=bool(v.mIsPlayer),
            ))
        class_cars = sorted((c for c in cars if c.car_class == my_class and c.position), key=lambda c: c.position)
        class_pos = next((i + 1 for i, c in enumerate(class_cars) if c.is_player), None)
        for i, c in enumerate(class_cars):
            c.class_position = i + 1

        # Gaps to the cars we're racing: the class positions either side of us. Both are measured
        # against the overall leader, so the difference is the gap (plus whole laps if lapped).
        by_id = {v.mID: v for v in veh}
        lap_t = me.mEstimatedLapTime if me.mEstimatedLapTime > 0 else (me.mBestLapTime or 0)

        def race_gap(front, back) -> float | None:
            if front is None or back is None:
                return None
            g = back.mTimeBehindLeader - front.mTimeBehindLeader
            g += (back.mLapsBehindLeader - front.mLapsBehindLeader) * lap_t
            return g if g >= 0 else None

        ahead_c = class_cars[class_pos - 2] if class_pos and class_pos > 1 else None
        behind_c = class_cars[class_pos] if class_pos and class_pos < len(class_cars) else None
        class_gap_ahead = race_gap(by_id.get(ahead_c.idx), me) if ahead_c else None
        class_gap_behind = race_gap(me, by_id.get(behind_c.idx)) if behind_c else None
        is_race = 10 <= sc.mSession <= 13

        # Car behind on track (any class) to warn about faster classes.
        behind_name = None
        behind_class = None
        if track_len:
            my_d = me.mLapDist
            best = None
            for v in veh:
                if v.mIsPlayer or v.mInPits:
                    continue
                gap_m = (my_d - v.mLapDist) % track_len
                if 0 < gap_m < 300 and (best is None or gap_m < best[0]):
                    best = (gap_m, v)
            if best:
                behind_name = _s(best[1].mDriverName)
                behind_class = _s(best[1].mVehicleClass)

        # Spotter: positions of every car (telemetry updates them at full rate, unlike scoring).
        # Our orientation rows convert local vectors to world: local +x is left, local +z is backwards.
        o = p.mOri
        left_v = (o[0].x, o[1].x, o[2].x)
        fwd_v = (-o[0].z, -o[1].z, -o[2].z)
        in_pits = {v.mID for v in veh if v.mInPits}
        others = []
        for i in range(min(tel.activeVehicles, MAX_VEH)):
            t_ = tel.telemInfo[i]
            if i == tel.playerVehicleIdx or t_.mID == p.mID or t_.mID in in_pits:
                continue
            others.append((t_.mPos.x, t_.mPos.y, t_.mPos.z))
        spot_l, spot_r, spot_b = classify((p.mPos.x, p.mPos.y, p.mPos.z), unit(fwd_v), unit(left_v), others)

        wheels = []
        for w in p.mWheel:
            temps = tuple(_k_to_c(t) or 0.0 for t in w.mTemperature)
            wheels.append(Wheel(
                surface_c=sum(temps) / 3 if any(temps) else None,
                carcass_c=_k_to_c(w.mTireCarcassTemperature),
                temps_c=temps if any(temps) else None,
                pressure_kpa=w.mPressure or None,
                wear=w.mWear if 0 < w.mWear <= 1.0 else None,
                brake_c=w.mBrakeTemp if w.mBrakeTemp > 1 else None,
                optimal_c=_k_to_c(w.mOptimalTemp) if w.mOptimalTemp > 200 else (w.mOptimalTemp or None),
                flat=bool(w.mFlat),
            ))

        dents = list(p.mDentSeverity)
        damage = {}
        if max(dents) > 0:
            damage["bodywork"] = sum(dents) / 16.0
        if p.mDetached:
            damage["aero_parts"] = 1.0
        for name, w in zip(("FL", "FR", "RL", "RR"), p.mWheel):
            if w.mDetached:
                damage[f"wheel_{name}"] = 1.0

        ve = p.mVirtualEnergy
        if ve and ve > 1.5:  # some builds report percent
            ve = ve / 100.0

        speed_ms = (p.mLocalVel.x ** 2 + p.mLocalVel.y ** 2 + p.mLocalVel.z ** 2) ** 0.5
        cur_lap_time = sc.mCurrentET - me.mLapStartET if me.mLapStartET > 0 else None
        in_pits = bool(me.mInPits) or bool(p.mCurrentSector & 0x80000000)
        sector = p.mCurrentSector & 0x7FFFFFFF

        return Snapshot(
            sim=self.name, t=sc.mCurrentET, on_track=bool(sc.mInRealtime), session=session,
            track=_s(sc.mTrackName), track_length_m=track_len, car_name=_s(p.mVehicleName),
            car_class=my_class,
            # Timed races report a huge placeholder lap count; only trust a realistic one.
            laps_total=sc.mMaxLaps if 0 < sc.mMaxLaps < 500 else None,
            time_remaining=(sc.mEndET - sc.mCurrentET) if sc.mEndET > 0
            else (sc.mSessionTimeRemaining if 0 < sc.mSessionTimeRemaining < 360000 else None),
            race_started=sc.mGamePhase >= 5,
            lap=me.mTotalLaps + 1, lap_dist_m=me.mLapDist,
            lap_pct=(me.mLapDist / track_len) if track_len else None,
            sector=sector if sector in (0, 1, 2) else None,
            current_lap_time=cur_lap_time,
            last_lap_time=me.mLastLapTime if me.mLastLapTime > 0 else None,
            best_lap_time=me.mBestLapTime if me.mBestLapTime > 0 else None,
            current_lap_invalid=bool(p.mLapInvalidated),
            delta_to_best=p.mDeltaBest if abs(p.mDeltaBest) < 60 else None,
            position=me.mPlace, class_position=class_pos, num_cars=n,
            gap_ahead=class_gap_ahead if is_race else (p.mTimeGapCarAhead if p.mTimeGapCarAhead > 0 else None),
            gap_behind=class_gap_behind if is_race else (p.mTimeGapCarBehind if p.mTimeGapCarBehind > 0 else None),
            car_ahead=ahead_c.name if ahead_c and is_race else None,
            car_behind=behind_c.name if behind_c and is_race else behind_name,
            car_behind_class=behind_class,
            car_behind_faster_class=bool(behind_class and class_rank(behind_class) < class_rank(my_class)),
            blue_flag=me.mFlag == 6,
            spot_left=spot_l, spot_right=spot_r, spot_behind_m=spot_b,
            speed_kph=speed_ms * 3.6, throttle=p.mUnfilteredThrottle, brake=p.mUnfilteredBrake,
            steer=p.mUnfilteredSteering, gear=p.mGear, rpm=p.mEngineRPM,
            fuel_l=p.mFuel, fuel_capacity_l=p.mFuelCapacity or None,
            virtual_energy=ve if ve and ve > 0 else None,
            battery=p.mBatteryChargeFraction if p.mElectricBoostMotorState else None,
            wheels=wheels, tyre_compound=_s(p.mFrontTireCompoundName) or None,
            brake_bias_rear=p.mRearBrakeBias or None,
            in_pit_lane=in_pits, pit_limiter=bool(p.mSpeedLimiterActive or p.mSpeedLimiter),
            flag=flag, yellow_sectors=yellow_sectors, damage=damage, penalties=me.mNumPenalties,
            track_limit_warnings=(p.mTrackLimitsSteps // max(1, sc.mTrackLimitsStepsPerPoint))
            if sc.mTrackLimitsStepsPerPoint else None,
            rain=sc.mRaining, track_wetness=sc.mAvgPathWetness, air_temp_c=sc.mAmbientTemp,
            track_temp_c=sc.mTrackTemp, cars=cars,
            extra={"tc": p.mTC, "abs": p.mABS, "motor_map": p.mMotorMap, "regen_kw": p.mRegen,
                   "pit_state": me.mPitState, "num_pitstops": me.mNumPitstops},
        )

    def diagnose(self) -> str:
        lines = [f"ctypes layout size: {C.sizeof(Layout):,} bytes",
                 f"  TelemInfo {C.sizeof(TelemInfo)}  VehScoring {C.sizeof(VehScoring)}  ScoringInfo {C.sizeof(ScoringInfo)}"]
        if not self.connect():
            lines.append("LMU_Data mapping not found: is LMU running and on track? (Settings > Gameplay > Enable Plugins)")
            return "\n".join(lines)
        d = self._copy()
        sc, tel = d.scoring.scoringInfo, d.telemetry
        p = tel.telemInfo[min(tel.playerVehicleIdx, MAX_VEH - 1)]
        lines += [
            f"game version: {d.generic.gameVersion}",
            f"scoring track: '{_s(sc.mTrackName)}'  telemetry track: '{_s(p.mTrackName)}'  (should match)",
            f"vehicles: {sc.mNumVehicles}  active telem: {tel.activeVehicles}  player idx: {tel.playerVehicleIdx}",
            f"player vehicle: '{_s(p.mVehicleName)}'  fuel {p.mFuel:.1f}/{p.mFuelCapacity:.1f} L  VE {p.mVirtualEnergy:.3f}",
            f"tyre temps (C): {[round(_k_to_c(w.mTemperature[1]) or 0) for w in p.mWheel]}  wear: {[round(w.mWear, 3) for w in p.mWheel]}",
        ]
        # Spotter check: park next to another car and confirm left/right are the right way round.
        o = p.mOri
        left_v, fwd_v = unit((o[0].x, o[1].x, o[2].x)), unit((-o[0].z, -o[1].z, -o[2].z))
        near = []
        for i in range(min(tel.activeVehicles, MAX_VEH)):
            t_ = tel.telemInfo[i]
            if i == tel.playerVehicleIdx:
                continue
            d = (t_.mPos.x - p.mPos.x, t_.mPos.y - p.mPos.y, t_.mPos.z - p.mPos.z)
            along = sum(a * b for a, b in zip(d, fwd_v))
            lat = sum(a * b for a, b in zip(d, left_v))
            if abs(along) < 40 and abs(lat) < 20:
                near.append(f"{abs(along):.0f} m {'ahead' if along > 0 else 'behind'}, "
                            f"{abs(lat):.1f} m to your {'LEFT' if lat > 0 else 'RIGHT'}")
        lines.append("cars within 40 m (check sides): " + ("; ".join(near) if near else "none"))
        return "\n".join(lines)
