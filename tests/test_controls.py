import unittest
import numpy as np
from controls import Controls, index_finger_pointing, two_fingers_up
from continents import continent_at, screen_to_geo
from earth import Earth, compose

def hand(x,y=.5,pinch=True):
    p=np.zeros((21,3));p[:,:2]=[x,y]
    p[0,1]=y+.12;p[9,1]=y-.04
    p[4,:2]=[x-.01,y];p[8,:2]=[x+.01 if pinch else x+.15,y]
    return p

def fingers(x=.7):
    p=hand(x,pinch=False)
    p[4,:2]=[x-.1,.5]
    p[6,:2]=[x,.40];p[8,:2]=[x,.25]
    p[10,:2]=[x+.03,.40];p[12,:2]=[x+.03,.23]
    for tip,joint in [(16,14),(20,18)]:
        p[joint,:2]=[x,.43];p[tip,:2]=[x,.54]
    return p

def pair(distance):
    return {'Left':hand(.5-distance/2),'Right':hand(.5+distance/2)}

class Tests(unittest.TestCase):
    def summon(self):
        c=Controls();c.update(pair(.06),1,now=0);c.update(pair(.4),1,now=.1)
        self.assertTrue(c.visible)
        return c
    def test_requires_join_then_separate(self):
        c=Controls();c.update(pair(.4),1);self.assertFalse(c.visible)
        c.update(pair(.06),1);self.assertFalse(c.visible)
        c.update(pair(.4),1);self.assertTrue(c.visible)
    def test_release_cancels_summon(self):
        c=Controls();c.update(pair(.06),1);c.update({},1)
        c.update(pair(.4),1);self.assertFalse(c.visible)
    def test_resize_both_directions(self):
        c=self.summon();size=c.diameter;c.update(pair(.7),1)
        self.assertGreater(c.diameter,size)
        size=c.diameter;c.update(pair(.2),1);self.assertLess(c.diameter,size)

    def test_two_raised_fingers_allow_spacing_and_relaxed_other_fingers(self):
        p=fingers();self.assertTrue(two_fingers_up(p,1))
        p[12]=[.73,.54,0];self.assertFalse(two_fingers_up(p,1))
        p=fingers();p[12,0]+=.15;self.assertTrue(two_fingers_up(p,1))
        p=fingers();p[16,1]=.2;self.assertTrue(two_fingers_up(p,1))
        p=fingers();p[:,1]=1-p[:,1];self.assertFalse(two_fingers_up(p,1))

    def swipe(self,c=None,fps=30,duration=.4,pincher='Left',pointer='Right'):
        c=self.summon() if c is None else c
        start=c.last_time+.1
        for i in range(round(fps*duration)+1):
            x=.8-.3*i/(fps*duration)
            c.update({pincher:hand(.3),pointer:fingers(x)},1,now=start+i/fps)
        return c

    def test_either_hand_swipes_left_and_stops_immediately(self):
        for pincher,pointer in [('Left','Right'),('Right','Left')]:
            c=self.swipe(pincher=pincher,pointer=pointer)
            self.assertLess(c.yaw,0);self.assertLess(c.spin_speed,0)
            self.assertEqual(c.pitch,.12)
            yaw=c.yaw
            c.update({'Left':hand(.3),'Right':fingers(.5)},1,now=c.last_time+.1)
            self.assertEqual(c.yaw,yaw)
            self.assertEqual(c.spin_speed,0)
            self.assertFalse(c.spinning)

    def test_held_pose_stays_still_anywhere_in_frame(self):
        for x in [.15,.5,.85]:
            for yshift in [-.18,.25]:
                c=self.summon();p=fingers(x);p[:,1]+=yshift
                for i in range(31):
                    c.update({'Left':hand(.3),'Right':p},1,now=.2+i/30)
                self.assertAlmostEqual(c.yaw,0.0)
                self.assertEqual(c.spin_speed,0.0)

    def test_brief_pose_dropout_is_bridged(self):
        c=self.summon();pose={'Left':hand(.3),'Right':fingers()}
        c.update(pose,1,now=.2)
        c.update({'Left':hand(.3)},1,now=.3)
        self.assertEqual(c.spin_speed,0.0)
        self.assertFalse(c.spinning)

    def test_rotation_speed_is_proportional_to_swipe(self):
        slow=self.swipe(duration=.8);fast=self.swipe(duration=.4)
        self.assertAlmostEqual(fast.spin_speed, 2*slow.spin_speed, delta=0.01)

    def test_repeated_swipes_do_not_accumulate_speed(self):
        c=self.swipe();speed=c.spin_speed
        self.swipe(c=c)
        self.assertAlmostEqual(c.spin_speed,speed)
        self.swipe(c=c,duration=.8)
        self.assertAlmostEqual(c.spin_speed,speed/2, delta=0.01)

    def test_speed_changes_within_one_swipe(self):
        c=self.summon()
        c.update({'Left':hand(.3),'Right':fingers(.8)},1,now=.2)
        c.update({'Left':hand(.3),'Right':fingers(.74)},1,now=.3)
        fast=c.spin_speed
        c.update({'Left':hand(.3),'Right':fingers(.73)},1,now=.4)
        self.assertLess(abs(c.spin_speed),abs(fast))
        self.assertGreater(abs(c.spin_speed),abs(fast/2))

    def test_old_gestures_and_pointer_alone_do_nothing(self):
        c=self.summon()
        for i in range(10):
            c.update({'Left':hand(.2+i*.03)},1,now=.2+i/30)
        c.update({'Right':fingers()},1,now=.6)
        self.assertEqual(c.yaw,0);self.assertEqual(c.pitch,.12)
        hidden=Controls()
        for i in range(10):
            hidden.update({'Left':hand(.3),'Right':fingers()},1,now=i/30)
        self.assertFalse(hidden.visible);self.assertEqual(hidden.yaw,0)

    def test_resize_overrides_spin_and_reset(self):
        c=self.swipe()
        yaw=c.yaw;size=c.diameter
        c.update(pair(.7),1,now=c.last_time+.1)
        self.assertEqual(c.yaw,yaw);self.assertGreater(c.diameter,size)
        self.assertFalse(c.spinning)
        c.reset();self.assertFalse(c.visible);self.assertEqual(c.yaw,0)

    def test_frame_rate_independence_and_reacquisition(self):
        a=self.swipe(fps=30);b=self.swipe(fps=60)
        self.assertAlmostEqual(a.spin_speed,b.spin_speed,delta=.02)
        a.update({},1,now=a.last_time+.1)
        self.assertEqual(a.spin_speed,0.0)
        a.update({'Left':hand(.3),'Right':fingers(.2)},1,now=a.last_time+.1)
        self.assertEqual(a.spin_speed,0.0)

    def test_vertical_finger_movement_does_not_change_orientation(self):
        c=self.summon()
        pose={'Left':hand(.3),'Right':fingers(.7)}
        c.update(pose,1,now=.2)
        original_yaw,original_pitch=c.yaw,c.pitch
        moved=fingers(.7);moved[:,1]-=.08
        c.update({'Left':hand(.3),'Right':moved},1,now=.3)
        self.assertEqual(c.yaw,original_yaw)
        self.assertEqual(c.pitch,original_pitch)
        self.assertEqual(c.spin_speed,0.0)


    def test_index_only_pointing_pose(self):
        p=fingers()
        p[12,:2]=[.73,.54]
        self.assertTrue(index_finger_pointing(p,1))
        p[12,:2]=[.73,.23]
        self.assertFalse(index_finger_pointing(p,1))

    def test_pinching_one_hand_and_index_pointing_other_selects(self):
        c=self.summon()
        pointer=fingers()
        pointer[12,:2]=[.73,.54]
        c.update({'Left':hand(.3,pinch=False),'Right':pointer},1,now=.2)
        c.update({'Left':hand(.3),'Right':pointer},1,now=.3)
        self.assertIsNotNone(c.continent_click)
        self.assertAlmostEqual(c.continent_click[0],pointer[8,0])
        self.assertAlmostEqual(c.continent_click[1],pointer[8,1])
        c.update({'Left':hand(.3),'Right':pointer},1,now=.4)
        self.assertIsNone(c.continent_click)

    def test_continent_hit_testing_and_screen_mapping(self):
        self.assertEqual(continent_at(-100,40),"North America")
        self.assertEqual(continent_at(20,0),"Africa")
        self.assertEqual(continent_at(135,-25),"Oceania")
        self.assertIsNone(continent_at(0,-55))
        c=self.summon()
        center=screen_to_geo(320,180,c,640,360)
        self.assertIsNotNone(center)
        self.assertIsNone(screen_to_geo(0,0,c,640,360))

    def test_only_sphere_changes_camera(self):
        renderer=Earth();c=Controls()
        bg=np.random.default_rng(1).integers(0,256,(360,640,3),dtype=np.uint8)
        np.testing.assert_array_equal(compose(renderer,c,bg),bg)
        c.visible=True;image=compose(renderer,c,bg)
        np.testing.assert_array_equal(image[:100],bg[:100])
        self.assertFalse(np.array_equal(image,bg))
        for center in [[0,0],[1,1],[-2,-2]]:
            c.center=np.array(center);self.assertEqual(compose(renderer,c,bg).shape,bg.shape)

    def test_antarctica_selection_including_both_longitude_edges(self):
        self.assertEqual(continent_at(0, -80), "Antarctica")
        self.assertEqual(continent_at(90, -80), "Antarctica")
        self.assertEqual(continent_at(179, -75), "Antarctica")
        self.assertEqual(continent_at(-179, -75), "Antarctica")
        self.assertEqual(continent_at(180, -80), "Antarctica")
        self.assertEqual(continent_at(-180, -80), "Antarctica")
        self.assertIsNone(continent_at(0, -60))

    def test_antarctica_highlight_and_border_rendering(self):
        from continents import draw_borders, highlight_continent
        texture = np.zeros((180, 360, 3), dtype=np.uint8)
        bordered = draw_borders(texture.copy())
        highlighted = highlight_continent(texture, "Antarctica")
        self.assertEqual(bordered.shape, texture.shape)
        self.assertEqual(highlighted.shape, texture.shape)
        self.assertTrue(np.any(highlighted[100:, :, :] != texture[100:, :, :]))


if __name__=='__main__': unittest.main()
